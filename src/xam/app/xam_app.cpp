/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include "xam/app/xam_apps.h"
#include <cstdio>
#include <cstring>
#include <string_view>

#include <rex/logging/log_category.h>
#include "xam/categories.h"
#include <rex/kernel/title_runtime.h>
#include <rex/xam/app_manager.h>
#include <rex/xam/content_manager.h>
#include <rex/xam/device.h>
#include "xam/enumerator_object.h"
#include "xam/xam_state.h"
#include <rex/platform/thread.h>
#include <rex/xam/title_lifecycle.h>
#include <rex/kernel/object/object_table.h>
#include <rex/kernel/object/object.h>

namespace rex {
namespace xam {

using namespace rex::kernel;
namespace apps {
using namespace rex::kernel;

XAMApp::XAMApp(const XAMKernelInterfaces& title, rex::xam::IContentManager& content)
    : rex::xam::XAMApplet(title, 0xFE), content_(content) {}

kernel::X_HRESULT XAMApp::DispatchMessageSync(u32 message, u32 buffer_ptr, u32 buffer_length) {
  auto buffer = membase_.TranslateVirtual(buffer_ptr);
  switch (message) {
    case 0x0002000E: {
      struct MessageData {
        be_u32 user_index;
        be_u32 unk_04;
        be_u32 extra_ptr;
        be_u32 buffer_ptr;
        be_u32 buffer_size;
        be_u32 unk_14;
        be_u32 length_ptr;
        be_u32 unk_1c;
      }* data = reinterpret_cast<MessageData*>(buffer);
      REXXAM_DEBUG(
          "XamAppEnumerateContentAggregate({}, {:08X}, {:08X}, {:08X}, {}, "
          "{:08X}, {:08X}, {:08X})",
          static_cast<u32>(data->user_index), static_cast<u32>(data->unk_04),
          static_cast<u32>(data->extra_ptr), static_cast<u32>(data->buffer_ptr),
          static_cast<u32>(data->buffer_size), static_cast<u32>(data->unk_14),
          static_cast<u32>(data->length_ptr), static_cast<u32>(data->unk_1c));
      auto extra = membase_.TranslateVirtual<X_KENUMERATOR_CONTENT_AGGREGATE*>(data->extra_ptr);
      auto content_buffer = membase_.TranslateVirtual(data->buffer_ptr);
      auto e = CurrentTitle().objects.Get<EnumeratorObject>(extra->handle);
      if (!e || !content_buffer || !extra) {
        return kernel::X_E_INVALIDARG;
      }
      REX_ASSERT(extra->magic == kernel::kStashSignature);
      if (data->buffer_size) {
        std::memset(content_buffer, 0, data->buffer_size);
      }
      u32 item_count = 0;
      auto result = e->write_items(data->buffer_ptr, content_buffer, &item_count);

      if (result == kernel::X_ERROR_SUCCESS && item_count >= 1) {
        if (data->length_ptr) {
          auto length_ptr = membase_.TranslateVirtual<be_u32*>(data->length_ptr);
          *length_ptr = 1;
        }
        return kernel::X_E_SUCCESS;
      }
      if (data->length_ptr) {
        *membase_.TranslateVirtual<be_u32*>(data->length_ptr) = 0;
      }
      return kernel::X_E_NO_MORE_FILES;
    }
    case 0x00020021: {
      struct MessageData {
        char unk_00[64];
        be_u32 unk_40; /**< `KeGetCurrentProcessType() < 1 ? 1 : 0` */
        be_u32 unk_44;
        be_u32 unk_48;
      }* data = reinterpret_cast<MessageData*>(buffer);
      REX_ASSERT(buffer_length == sizeof(MessageData));
      REXXAM_DEBUG("XAMApp(0x00020021)('{}', {:08X}, {:08X}, {:08X})", data->unk_00,
                   static_cast<u32>(data->unk_40), static_cast<u32>(data->unk_44),
                   static_cast<u32>(data->unk_48));
      const auto device_id = content_.GetContentDeviceID(
          std::string_view(data->unk_00, strnlen(data->unk_00, sizeof(data->unk_00))));
      const auto* device = device_id ? rex::xam::GetPlaceholderDevice(*device_id) : nullptr;
      if (!device) {
        return kernel::X_E_INVALIDARG;
      }
      *membase_.TranslateVirtual<be_u32*>(data->unk_44) = static_cast<u32>(device->device_type);
      return kernel::X_E_SUCCESS;
    }
    case 0x00021012: {
      REXXAM_DEBUG("XAMApp(0x00021012)");
      return kernel::X_E_SUCCESS;
    }
    case 0x0002B004: {
      // NUI runtime shutdown / camera release, sent when NuiInitialize fails or the title tears
      // NUI down. No buffer.
      std::fprintf(stderr, "[xamapp] NUI release (0x2B004)\n");
      return kernel::X_E_SUCCESS;
    }
    case 0x0002C00C: {
      // Identity feature/classifier registration: {u32 2, u32 flags, u32 0, u32 0x0101,
      // char* name, u32 name_length, ptr, ptr}.
      return kernel::X_E_SUCCESS;
    }
    case 0x0002C009: {
      // Identity event callback registration {u32 callback}. Its result is the result of the
      // runtime's identity init, so NuiInitialize needs success here.
      std::fprintf(stderr, "[xamapp] NUI identity callback registered\n");
      return kernel::X_E_SUCCESS;
    }
    case 0x0002A005:
    case 0x0002A006:
    case 0x0002A007:
    case 0x0002A008: {
      // Identity / biometric profile IO. Leaving the buffer alone tells the runtime xam holds no
      // biometric data.
      return kernel::X_E_SUCCESS;
    }
    case 0x0002B001: {
      std::fprintf(stderr, "[xamapp] NUI camera keep-alive len=%u\n", buffer_length);
      return kernel::X_E_SUCCESS;
    }
    case 0x0002B002: {
      // 2784-byte skeleton frame: +48 six 448-byte NUI_SKELETON_DATA, tracking state at +0 of
      // each (0 not tracked, 1 position only, 2 tracked). Log when the set of states changes.
      static u32 frames = 0;
      static u32 last_states = 0xFFFFFFFF;
      ++frames;
      u32 states = 0;
      if (buffer) {
        for (u32 i = 0; i < 6; ++i) {
          const u32 state = *reinterpret_cast<const be_u32*>(buffer + 48 + i * 448);
          states |= (state & 0xF) << (i * 4);
        }
      }
      if (states != last_states || frames % 300 == 1) {
        // +16 vFloorClipPlane, +32 vNormalToGravity (big-endian floats).
        float v[8] = {};
        if (buffer) {
          for (u32 i = 0; i < 8; ++i) {
            const u32 bits = *reinterpret_cast<const be_u32*>(buffer + 16 + i * 4);
            std::memcpy(&v[i], &bits, 4);
          }
        }
        std::fprintf(stderr,
                     "[xamapp] NUI skeleton frame %u states=%06X floor=(%.3f %.3f %.3f %.3f) "
                     "gravity=(%.3f %.3f %.3f %.3f)\n",
                     frames, states, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        // +2748 depth texture bits, +2752 pitch (80x60), +2756 player-index texture bits,
        // +2760 pitch (320x240); 16-bit big-endian pixels with the player index in the low 3 bits.
        if (buffer) {
          struct Plane {
            const char* name;
            u32 bits, pitch, width, height;
          } planes[] = {
              {"mask", *reinterpret_cast<const be_u32*>(buffer + 2756),
               *reinterpret_cast<const be_u32*>(buffer + 2760), 320, 240},
              {"depth", *reinterpret_cast<const be_u32*>(buffer + 2748),
               *reinterpret_cast<const be_u32*>(buffer + 2752), 80, 60},
          };
          for (const Plane& plane : planes) {
            if (!plane.bits || plane.pitch < plane.width * 2) {
              std::fprintf(stderr, "[xamapp]   %s bits=%08X pitch=%u (unreadable)\n", plane.name,
                           plane.bits, plane.pitch);
              continue;
            }
            const u8* base = membase_.TranslateVirtual(plane.bits);
            u32 non_zero = 0, indexed[8] = {};
            u64 sum = 0;
            for (u32 y = 0; y < plane.height; ++y) {
              for (u32 x = 0; x < plane.width; ++x) {
                const u16 value = *reinterpret_cast<const be_u16*>(base + y * plane.pitch + x * 2);
                if (value) {
                  ++non_zero;
                  sum += value;
                }
                ++indexed[value & 7];
              }
            }
            std::fprintf(stderr,
                         "[xamapp]   %s bits=%08X pitch=%u: %u non-zero, mean %.1f, indices "
                         "%u %u %u %u %u %u %u\n",
                         plane.name, plane.bits, plane.pitch, non_zero,
                         non_zero ? static_cast<double>(sum) / non_zero : 0.0, indexed[1],
                         indexed[2], indexed[3], indexed[4], indexed[5], indexed[6], indexed[7]);
            if (frames == 601) {
              // Temporary diagnostic: keep one frame of each plane.
              char path[96];
              std::snprintf(path, sizeof(path), "C:/dev/rdump/hud_%s_%ux%u_p%u.bin", plane.name,
                            plane.width, plane.height, plane.pitch);
#ifdef _WIN32
              FILE* f = nullptr;
              if (fopen_s(&f, path, "wb") != 0) {
                f = nullptr;
              }
#else
              FILE* f = std::fopen(path, "wb");
#endif
              if (f) {
                std::fwrite(base, 1, plane.pitch * plane.height, f);
                std::fclose(f);
              }
            }
          }
        }
        last_states = states;
      }
      return kernel::X_E_SUCCESS;
    }
    case 0x0002B003: {
      std::fprintf(stderr, "[xamapp] NUI HUD initialize len=%u\n", buffer_length);
      return kernel::X_E_SUCCESS;
    }
    case 0x0002B006:
    case 0x0002B00C: {
      std::fprintf(stderr, "[xamapp] NUI tilt status report msg=%04X len=%u\n", message,
                   buffer_length);
      return kernel::X_E_SUCCESS;
    }
    case 0x00022005: {
      struct MessageData {
        be_u32 unk_00;
        be_u32 unk_04;
      }* data = reinterpret_cast<MessageData*>(buffer);
      REX_ASSERT(buffer_length == sizeof(MessageData));
      REXXAM_DEBUG("XAMApp(0x00022005)(%.8X, %.8X)", static_cast<u32>(data->unk_00),
                   static_cast<u32>(data->unk_04));
      return kernel::X_E_SUCCESS;
    }
    default:
      break;
  }
  REXXAM_FAIL(kernel::X_E_FAIL,
              "Unimplemented XAM message app={:08X}, msg={:08X}, arg1={:08X}, "
              "arg2={:08X}",
              GetAppID(), message, buffer_ptr, buffer_length);
}

}  // namespace apps

}  // namespace xam
}  // namespace rex
