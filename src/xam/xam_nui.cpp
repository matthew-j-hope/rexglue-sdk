/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <rex/logging/log_category.h>
#include <rex/ppc/hook.h>
#include <rex/memory/mapped_ptr.h>
#include <rex/kernel/title_runtime.h>
#include "xam/xam_bodies.h"

namespace rex {
namespace xam {

struct X_NUI_DEVICE_STATUS {
  be_u32 camera_status;
  be_u32 tilt_status;
  be_u32 mic_status;
  be_u32 status_bits;
};
static_assert(sizeof(X_NUI_DEVICE_STATUS) == 0x10, "X_NUI_DEVICE_STATUS must match the XDK ABI");

void XamNuiGetDeviceStatus_entry(GuestPtrT<X_NUI_DEVICE_STATUS> status_ptr) {
  status_ptr.Zero();
  // status_bits: 0x2 = sensor connected (the title then brings up the Kinect audio path),
  // 0x1 = present, 0x4 = "the sensor needs attention" (XamShowNuiHardwareRequiredUI), 0x40/0x44
  // = xam error states. Kinect Party pauses its activity holder whenever this reads 0, 4 or 0x40
  // (sub_829C8210), so report a connected, ready sensor.
  constexpr u32 status = 3;
  status_ptr->camera_status = 1;
  status_ptr->tilt_status = 1;
  status_ptr->mic_status = 1;
  status_ptr->status_bits = status;
  static u32 calls = 0;
  if (calls < 32) {
    std::fprintf(stderr, "[nui] XamNuiGetDeviceStatus #%u -> status_bits=%u\n", calls, status);
    ++calls;
  }
}

constexpr u32 kNuiTiltStatusSize = 0x50;
constexpr u32 kNuiTiltStatusSignature = 0x58745373;

struct X_NUI_TILT_STATUS {
  be_u32 cb_size;
  be_u32 signature;
  u8 reserved0[0x18];
  be_u32 accel_x;
  be_u32 accel_y;
  be_u32 accel_z;
  be_u32 status_flags;
  be_u32 floor_plane[4];
  be_u32 floor_flags;
  be_u32 floor_accel_x;
  be_u32 floor_accel_y;
  be_u32 floor_accel_z;
};
static_assert(sizeof(X_NUI_TILT_STATUS) == 0x50, "X_NUI_TILT_STATUS must match the XDK ABI");

u32 XamNuiCameraTiltGetStatus_entry(GuestPtrT<X_NUI_TILT_STATUS> block_ptr) {
  static u32 calls = 0;
  if (calls++ < 8) {
    std::fprintf(stderr, "[nui] XamNuiCameraTiltGetStatus(0x%08X)\n",
                 block_ptr ? block_ptr.GetGuestAddress() : 0);
  }
  if (!block_ptr) {
    return 0x80070057u;
  }
  auto* block = block_ptr.GetHostPtr();
  if (!block || static_cast<u32>(block->cb_size) != kNuiTiltStatusSize ||
      static_cast<u32>(block->signature) != kNuiTiltStatusSignature) {
    return 0x80070057u;
  }
  std::memset(block, 0, sizeof(*block));
  block->cb_size = kNuiTiltStatusSize;
  block->signature = kNuiTiltStatusSignature;
  // The auto-tilt driver reads atan2(accel_z, accel_y). A level sensor has gravity on the
  // y leg, so report 981 milli-g there and nothing on the sine leg, with the motor idle.
  block->accel_x = 0;
  block->accel_y = 981;
  block->accel_z = 0;
  block->status_flags = 0;
  return 0;
}

u32 XamNuiCameraElevationGetAngle_entry(MappedU32 angle_ptr, MappedU32 status_ptr) {
  static u32 calls = 0;
  if (calls++ < 8) {
    std::fprintf(stderr, "[nui] XamNuiCameraElevationGetAngle(0x%08X, 0x%08X)\n",
                 angle_ptr ? angle_ptr.GetGuestAddress() : 0,
                 status_ptr ? status_ptr.GetGuestAddress() : 0);
  }
  if (angle_ptr) {
    *angle_ptr = 0;
  }
  if (status_ptr) {
    *status_ptr = 0;
  }
  return 0;
}

u32 XamNuiCameraElevationSetAngle_entry(u32 degrees) {
  (void)degrees;
  return 0;
}

u32 XamNuiCameraElevationStopMovement_entry() {
  return 0;
}

u32 XamNuiCameraRememberFloor_entry(u64 plane_ab, u64 plane_cd, u32 flag) {
  (void)plane_ab;
  (void)plane_cd;
  (void)flag;
  return 0;
}

u32 XamNuiCameraTiltReportStatus_entry(u32 message, u32 value) {
  (void)message;
  (void)value;
  return 0;
}

u32 XamNuiCameraTiltSetCallback_entry(u32 callback) {
  (void)callback;
  return 0;
}

u32 XamNuiGetDeviceSerialNumber_entry(MappedVoid buffer) {
  if (buffer) {
    buffer.Zero(16);
    std::memcpy(buffer.GetHostPtr(), "0000000000000000", 16);
  }
  return 0;
}

u64 XamNuiIdentityGetSessionId_entry() {
  static u32 calls = 0;
  if (calls++ < 4) {
    std::fprintf(stderr, "[nui] XamNuiIdentityGetSessionId -> 0x100000001\n");
  }
  return 0x0000000100000001ull;
}

u32 XamUserNuiGetUserIndex_entry(u32 unk, MappedU32 index_ptr) {
  static u32 calls = 0;
  if (calls++ < 8) {
    std::fprintf(stderr, "[nui] XamUserNuiGetUserIndex(%u) -> 0\n", unk);
  }
  if (index_ptr) {
    *index_ptr = 0;
  }
  return 0;
}

u32 XamUserNuiGetEnrollmentIndex_entry(MappedU32 index_ptr) {
  static u32 calls = 0;
  if (calls++ < 8) {
    std::fprintf(stderr, "[nui] XamUserNuiGetEnrollmentIndex -> 0\n");
  }
  if (index_ptr) {
    *index_ptr = 0;
  }
  return 0;
}

u32 XamShowNuiTroubleshooterUI_entry([[maybe_unused]] u32 unk1, [[maybe_unused]] u32 unk2,
                                     [[maybe_unused]] u32 unk3) {
  return 0;
}

}  // namespace xam
}  // namespace rex

REX_XAM_BODY(__imp__XamNuiGetDeviceStatus, rex::xam::XamNuiGetDeviceStatus_entry)
REX_XAM_BODY(__imp__XamNuiCameraTiltGetStatus, rex::xam::XamNuiCameraTiltGetStatus_entry)
REX_XAM_BODY(__imp__XamNuiCameraElevationGetAngle, rex::xam::XamNuiCameraElevationGetAngle_entry)
REX_XAM_BODY(__imp__XamNuiCameraElevationSetAngle, rex::xam::XamNuiCameraElevationSetAngle_entry)
REX_XAM_BODY(__imp__XamNuiCameraElevationStopMovement,
             rex::xam::XamNuiCameraElevationStopMovement_entry)
REX_XAM_BODY(__imp__XamNuiCameraRememberFloor, rex::xam::XamNuiCameraRememberFloor_entry)
REX_XAM_BODY(__imp__XamNuiCameraTiltReportStatus, rex::xam::XamNuiCameraTiltReportStatus_entry)
REX_XAM_BODY(__imp__XamNuiCameraTiltSetCallback, rex::xam::XamNuiCameraTiltSetCallback_entry)
REX_XAM_BODY(__imp__XamNuiGetDeviceSerialNumber, rex::xam::XamNuiGetDeviceSerialNumber_entry)
REX_XAM_BODY(__imp__XamNuiIdentityGetSessionId, rex::xam::XamNuiIdentityGetSessionId_entry)
REX_XAM_BODY(__imp__XamUserNuiGetUserIndex, rex::xam::XamUserNuiGetUserIndex_entry)
REX_XAM_BODY(__imp__XamUserNuiGetEnrollmentIndex, rex::xam::XamUserNuiGetEnrollmentIndex_entry)
REX_XAM_BODY(__imp__XamShowNuiTroubleshooterUI, rex::xam::XamShowNuiTroubleshooterUI_entry)
