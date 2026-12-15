/**
 * @file        kernel/xboxkrnl/xboxkrnl_nui_camera.cpp
 * @brief       PsCamDeviceRequest: the Kinect camera transport used by the NUI runtime that
 *              Kinect titles link statically.
 *
 * Ported from xenia-kinect (src/xenia/kernel/xam/nui_camera.cc, docs/nui.md "Frame transport").
 * The runtime probes the device state with code 0 (1 = not present, 4 = present and needing
 * configuration, 2 = configured and streaming), configures the camera with codes 27, 24, 33, 13,
 * 14/11, 25 and 15, and then queues depth and colour buffers with code 5. A queued buffer is
 * answered STATUS_PENDING and completed later by calling the guest completion routine
 * completion(request, status, bytes) from a thread that can run guest code.
 *
 * There is no sensor behind this camera. A host NuiCameraFrameSource (SetNuiCameraFrameSource)
 * can draw the depth and colour frames; without one, depth frames show an empty room (a wall at
 * KP_NUI_WALL_MM, default 3500 mm; the camera is 0.8 m above the floor) and colour frames are
 * black, so the runtime streams normally and the skeletal tracker sees nobody. Set REX_NUI_CAMERA=0 to report no camera at all.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include <rex/chrono.h>
#include <rex/ppc/guest_memory.h>
#include <rex/kernel/function_dispatcher.h>
#include <rex/kernel/nui_camera_source.h>
#include <rex/kernel/object/kernel_thread.h>
#include <rex/kernel/thread_registry.h>
#include <rex/kernel/thread_state.h>
#include <rex/kernel/title_runtime.h>
#include <rex/kernel/types/status.h>
#include <rex/memory/mapped_ptr.h>
#include <rex/platform/thread.h>
#include <rex/ppc/hook.h>
#include <rex/types.h>

#include "kernel/kernel.h"
#include "kernel/title_state.h"

namespace rex::kernel {
namespace xboxkrnl {
namespace {

// Request codes (NUI runtime 2.0.11775).
enum : u32 {
  kQueryState = 0,
  kStop = 2,
  kQueueBuffer = 5,
  kGetDepthTable = 11,
  kGetVersion = 13,
  kGetDepthParameters = 14,
  kSetTiming = 15,
  kGetRawToDepthTable = 24,
  kGetTiming = 25,
  kConfigure = 27,
  kUnpackFrame = 30,
  kSetMode = 33,
  kSetExposure = 35,
  kGetExposure = 36,
};

enum : u32 {
  kDeviceNotPresent = 1,
  kDeviceReady = 2,
  kDeviceNeedsConfiguration = 4,
};

enum : u32 {
  kImageColour = 2,
  kImageDepth = 4,
};

constexpr u32 kStatusPending = 0x103;
constexpr u32 kStatusCancelled = 0xC0000120;
constexpr u32 kStatusNotSupported = 0xC00000BB;
constexpr u32 kStatusDeviceNotConnected = 0xC000009D;
constexpr u32 kStatusDeviceNotReady = 0xC00000A3;
constexpr u32 kStatusInvalidParameter = 0xC000000D;

constexpr u32 kDepthFrameSize = 0x96000;  // 640x480 16-bit
constexpr u32 kFrameWidth = 640;
constexpr u32 kFrameHeight = 480;
constexpr u32 kFrameSequenceOffset = 64;
constexpr u32 kFrameTimestampOffset = 72;

// Common request header offsets.
constexpr u32 kArg0 = 4;
constexpr u32 kContext = 16;
constexpr u32 kCompletion = 20;
constexpr u32 kImageType = 24;
constexpr u32 kBuffer = 28;
constexpr u32 kLength = 32;

constexpr u8 kFirmwareMajor = 5;
constexpr u8 kFirmwareMinor = 1;
constexpr u32 kRawToDepthTableEntries = 8192;
constexpr u32 kTimingFramePeriodIndex = 8;
constexpr u32 kDepthFramePeriodUs = 33333;

// ---- Depth encoding (xenia-kinect src/xenia/nui/nui_depth_convert.{h,cc}) ----
// The ring holds an index into the runtime's 8192-entry raw-to-depth table; code 24 fills that
// table, and code 14 supplies the calibration whose curve the runtime builds its own table from.
constexpr double kLutEntriesPerUnit = 16.0;
constexpr double kLutUnitsPerMm = 0.1;
constexpr u32 kLutIndexLimit = 4000;
constexpr u16 kLutDepthMinMm = 400;
constexpr u16 kLutDepthMaxMm = 4000;
constexpr u32 kLutIndexMax = kLutIndexLimit - 1;
constexpr u32 kLutIndexAtMaxDepth = kLutIndexLimit / 2;
constexpr double kLutDepthScaleMm =
    (kLutDepthMaxMm - kLutDepthMinMm) / (1.0 / kLutIndexAtMaxDepth - 1.0 / kLutIndexMax);
constexpr double kLutDepthOffsetMm = kLutDepthMaxMm - kLutDepthScaleMm / kLutIndexAtMaxDepth;
constexpr u16 kCalibrationWidth = 640;
constexpr u16 kCalibrationHeight = 480;
constexpr double kCalibrationA = 1.0;
constexpr double kCalibrationB = -kLutDepthScaleMm / kCalibrationHeight;
constexpr double kCalibrationC = (kLutDepthOffsetMm - 1.0) * kLutUnitsPerMm;
constexpr double kCalibrationD = kLutUnitsPerMm;

u16 LutEntryFromIndex(u32 index) {
  const double width_scale = static_cast<double>(kCalibrationWidth / 640);
  const double height = static_cast<double>(kCalibrationHeight);
  const double k = 1.0 / ((width_scale * height) * kCalibrationA);
  const double k_height = k * height;
  const double k_height_d = k_height * kCalibrationD;
  const double k_height_b = k_height * kCalibrationB;
  const double index_k = static_cast<double>(index) * k;
  const double ratio = (index_k - k_height_b) / index_k;
  const double value = std::fma(ratio, k_height_d, kCalibrationC) * kLutEntriesPerUnit;
  i32 truncated;
  if (std::isnan(value)) {
    truncated = 0;
  } else if (value >= 2147483647.0) {
    truncated = std::numeric_limits<i32>::max();
  } else if (value <= -2147483648.0) {
    truncated = std::numeric_limits<i32>::min();
  } else {
    truncated = static_cast<i32>(value);
  }
  return static_cast<u16>(static_cast<u32>(truncated));
}

u16 LutDepthMmFromIndex(u32 index) {
  if (index == 0 || index >= kLutIndexLimit) {
    return 0;
  }
  const double mm =
      static_cast<double>(LutEntryFromIndex(index)) / (kLutEntriesPerUnit * kLutUnitsPerMm);
  return static_cast<u16>(std::clamp<long>(std::lround(mm), 0, 65535));
}

u16 LutIndexFromDepthMm(u16 mm) {
  if (mm == 0 || mm > kLutDepthMaxMm) {
    return 0;
  }
  const double index = kLutDepthScaleMm / (static_cast<double>(mm) - kLutDepthOffsetMm);
  return static_cast<u16>(std::clamp<long>(std::lround(index), 1, kLutIndexMax));
}

u16 LutDepthTableEntry(u32 index) {
  if (index < kLutIndexAtMaxDepth || index > kLutIndexMax) {
    return 0;
  }
  return LutDepthMmFromIndex(index);
}

// ---- Guest memory helpers ----
u8* GuestPtr(u32 address) {
  return kernel::GetCurrentState().GetAddressSpace()->TranslateVirtual<u8*>(address);
}
u32 LoadU32(u32 address) {
  return *reinterpret_cast<const rex::be_u32*>(GuestPtr(address));
}
void StoreU32(u32 address, u32 value) {
  *reinterpret_cast<rex::be_u32*>(GuestPtr(address)) = value;
}
void StoreU16(u32 address, u16 value) {
  *reinterpret_cast<rex::be_u16*>(GuestPtr(address)) = value;
}
void StoreU64(u32 address, u64 value) {
  *reinterpret_cast<rex::be_u64*>(GuestPtr(address)) = value;
}
void StoreF64(u32 address, double value) {
  u64 bits;
  std::memcpy(&bits, &value, sizeof(bits));
  StoreU64(address, bits);
}

bool EnvValue(const char* name, std::string& out) {
#ifdef _WIN32
  char* value = nullptr;
  size_t size = 0;
  if (_dupenv_s(&value, &size, name) || !value) {
    return false;
  }
  out = value;
  std::free(value);
#else
  const char* value = std::getenv(name);
  if (!value) {
    return false;
  }
  out = value;
#endif
  return true;
}

std::atomic<NuiCameraFrameSource*> g_frame_source{nullptr};

struct PendingRequest {
  u32 request = 0;
  u32 image_type = 0;
  u32 buffer = 0;
  u32 length = 0;
  u32 completion = 0;
};

class NuiCamera {
 public:
  static NuiCamera& Get() {
    static NuiCamera camera;
    return camera;
  }

  bool present() const { return present_; }

  u32 HandleRequest(u32 request_ptr);

 private:
  NuiCamera() {
    std::string value;
    present_ = !(EnvValue("REX_NUI_CAMERA", value) && value == "0");
    const int wall_mm = EnvValue("KP_NUI_WALL_MM", value) ? std::atoi(value.c_str()) : 3500;
    wall_mm_ = static_cast<u16>(std::clamp(wall_mm, 400, 8000));
    wall_index_ = LutIndexFromDepthMm(wall_mm_);
    if (EnvValue("KP_NUI_FAKE_PLAYER", value)) {
      fake_player_from_ = static_cast<u32>(std::max(1, std::atoi(value.c_str())));
    }
  }

  void RenderScene(std::vector<rex::be_u16>& frame, u32 sequence) const;

  bool EnsureFeedThread();
  void FeedThreadMain();
  void CompleteRequest(const PendingRequest& request, u32 status, u32 bytes);
  void CancelQueued(std::deque<PendingRequest>& queue);

  bool present_ = true;
  u16 wall_index_ = 0;
  u16 wall_mm_ = 3500;
  u32 fake_player_from_ = 0;  // depth frame number a synthetic player walks in at, 0 = never
  bool configured_ = false;
  u32 last_logged_state_ = 0;

  std::mutex mutex_;
  std::deque<PendingRequest> depth_;
  std::deque<PendingRequest> colour_;
  std::deque<PendingRequest> async_;
  std::deque<PendingRequest> cancelled_;
  bool feed_started_ = false;
  u32 depth_sequence_ = 0;
  u32 colour_sequence_ = 0;
};

u32 NuiCamera::HandleRequest(u32 request_ptr) {
  if (!request_ptr) {
    return kStatusInvalidParameter;
  }
  const u32 code = LoadU32(request_ptr);

  if (code == kQueryState) {
    u32 state = kDeviceNotPresent;
    {
      std::lock_guard lock(mutex_);
      if (present_) {
        state = configured_ ? kDeviceReady : kDeviceNeedsConfiguration;
      }
    }
    StoreU32(request_ptr + kArg0, state);
    if (state != last_logged_state_) {
      last_logged_state_ = state;
      std::fprintf(stderr, "[nuicam] device state -> %u\n", state);
    }
    return X_STATUS_SUCCESS;
  }
  if (!present_) {
    return kStatusDeviceNotConnected;
  }

  static u32 logged = 0;
  if (code != kQueueBuffer && logged < 64) {
    ++logged;
    std::fprintf(stderr, "[nuicam] request code %u at 0x%08X\n", code, request_ptr);
  }

  switch (code) {
    case kGetVersion: {
      u8* block = GuestPtr(request_ptr);
      block[4] = kFirmwareMajor;
      block[5] = kFirmwareMinor;
      block[6] = 0;
      block[7] = 0;
      return X_STATUS_SUCCESS;
    }
    case kGetRawToDepthTable: {
      const u32 table = LoadU32(request_ptr + 8);
      const u32 count = LoadU32(request_ptr + 12);
      if (count != kRawToDepthTableEntries || !table) {
        return kStatusInvalidParameter;
      }
      for (u32 i = 0; i < count; ++i) {
        StoreU16(table + i * 2, LutDepthTableEntry(i));
      }
      return X_STATUS_SUCCESS;
    }
    case kGetTiming: {
      for (u32 i = 0; i < 14; ++i) {
        StoreU32(request_ptr + 4 + i * 4, i == kTimingFramePeriodIndex ? kDepthFramePeriodUs : 0);
      }
      // Code 25 is the last query of the configuration: from here the device is streaming.
      std::lock_guard lock(mutex_);
      configured_ = true;
      return X_STATUS_SUCCESS;
    }
    case kGetDepthParameters: {
      // 4272-byte block: code, 1057 unknown words, then b, a (doubles), w, h (u16), a word,
      // c, d (doubles). Everything unknown is zeroed.
      std::memset(GuestPtr(request_ptr + 4), 0, 4272 - 4);
      const u32 tail = request_ptr + 4 + 1057 * 4;
      StoreF64(tail + 0, kCalibrationB);
      StoreF64(tail + 8, kCalibrationA);
      StoreU16(tail + 16, kCalibrationWidth);
      StoreU16(tail + 18, kCalibrationHeight);
      // c and d scale the depth-to-colour registration X-shift table the runtime builds from this
      // block (shift = entry / 16 pixels). Kinect Party scatters its registered depth through that
      // shift and builds the player mask from the result, so a depth-shaped table pushes nearly
      // every pixel off the frame. There is no colour camera here: report no shift.
      StoreF64(tail + 24, 0.0);
      StoreF64(tail + 32, 0.0);
      return X_STATUS_SUCCESS;
    }
    case kGetExposure: {
      // The 92-byte exposure block at +28, every value marked valid.
      const u32 e = request_ptr + 28;
      StoreU32(e + 0, 0x8000000F);
      StoreU32(e + 4, 2);
      for (u32 i = 0; i < 6; ++i) StoreU32(e + 8 + i * 4, 0);
      const u32 limits[4] = {0x1999, 0x1999, 0xCCCC, 0xCCCC};
      for (u32 i = 0; i < 4; ++i) StoreU32(e + 32 + i * 4, limits[i]);
      for (u32 i = 0; i < 4; ++i) StoreU32(e + 48 + i * 4, 0x00010000);
      StoreU32(e + 64, 0);
      return X_STATUS_SUCCESS;
    }
    case kUnpackFrame: {
      // Frames are delivered unpacked; report the unpacked size.
      const u32 out = LoadU32(request_ptr + kContext);
      if (!out) {
        return kStatusInvalidParameter;
      }
      StoreU32(out, kDepthFrameSize);
      return X_STATUS_SUCCESS;
    }
    case kQueueBuffer: {
      PendingRequest pending{request_ptr, LoadU32(request_ptr + kImageType),
                             LoadU32(request_ptr + kBuffer), LoadU32(request_ptr + kLength),
                             LoadU32(request_ptr + kCompletion)};
      const bool is_depth = pending.image_type == kImageDepth;
      const bool is_colour = pending.image_type == kImageColour;
      const bool length_fits = is_depth ? pending.length == kDepthFrameSize
                                        : pending.length && pending.length % 2 == 0 &&
                                              pending.length <= kDepthFrameSize;
      if ((!is_depth && !is_colour) || !length_fits || !pending.completion || !pending.buffer) {
        std::fprintf(stderr, "[nuicam] rejected frame request type=%u len=0x%X\n",
                     pending.image_type, pending.length);
        return kStatusInvalidParameter;
      }
      if (!EnsureFeedThread()) {
        return kStatusDeviceNotReady;
      }
      std::lock_guard lock(mutex_);
      auto& queue = is_depth ? depth_ : colour_;
      if (queue.size() >= 8) {
        return kStatusDeviceNotReady;
      }
      queue.push_back(pending);
      return kStatusPending;
    }
    case kSetTiming:
    case kSetExposure: {
      const u32 completion = LoadU32(request_ptr + kCompletion);
      if (!completion) {
        return X_STATUS_SUCCESS;
      }
      if (!EnsureFeedThread()) {
        return kStatusDeviceNotReady;
      }
      std::lock_guard lock(mutex_);
      async_.push_back(PendingRequest{request_ptr, 0, 0, 0, completion});
      return kStatusPending;
    }
    case kConfigure: {
      const u32 flags = LoadU32(request_ptr + kBuffer);  // bit 0 depth, bit 1 colour
      std::lock_guard lock(mutex_);
      configured_ = false;
      if (!(flags & 1)) CancelQueued(depth_);
      if (!(flags & 2)) CancelQueued(colour_);
      return X_STATUS_SUCCESS;
    }
    case kStop: {
      std::lock_guard lock(mutex_);
      configured_ = false;
      CancelQueued(depth_);
      CancelQueued(colour_);
      return X_STATUS_SUCCESS;
    }
    case kSetMode:
      return X_STATUS_SUCCESS;
    case kGetDepthTable:
    default:
      return kStatusNotSupported;
  }
}

void NuiCamera::CancelQueued(std::deque<PendingRequest>& queue) {
  // The runtime waits without a timeout for every queued request before it closes the camera,
  // so taken-back requests still reach their completion routine (from the feed thread).
  for (auto& request : queue) {
    cancelled_.push_back(request);
  }
  queue.clear();
}

bool NuiCamera::EnsureFeedThread() {
  std::lock_guard lock(mutex_);
  if (feed_started_) {
    return true;
  }
  TitleRuntime* runtime = GetProcessRuntime();
  if (!runtime) {
    return false;
  }
  auto thread = std::make_unique<KernelThread>(*runtime, 128 * 1024, 0, [this]() {
    FeedThreadMain();
    return 0;
  });
  thread->SetName("NUI Frame Feed");
  auto launched = runtime->GetThreadRegistry().Launch(std::move(thread));
  if (!launched) {
    std::fprintf(stderr, "[nuicam] could not start the frame feed thread\n");
    return false;
  }
  feed_started_ = true;
  std::fprintf(stderr, "[nuicam] frame feed started\n");
  return true;
}

void NuiCamera::CompleteRequest(const PendingRequest& request, u32 status, u32 bytes) {
  u64 args[] = {request.request, status, bytes};
  kernel::GetCurrentState().GetFunctionDispatcher()->Execute(
      KernelThread::GetCallingThread()->GetThreadState(), request.completion, args,
      std::size(args));
}

namespace {
struct Capsule {
  float x0, h0, x1, h1, r;  // millimetres: horizontal position, height above the floor, radius
};
float CapsuleDistance(const Capsule& c, float x, float h) {
  const float dx = c.x1 - c.x0, dh = c.h1 - c.h0;
  const float len2 = dx * dx + dh * dh;
  float t = len2 > 0 ? ((x - c.x0) * dx + (h - c.h0) * dh) / len2 : 0.f;
  t = std::clamp(t, 0.f, 1.f);
  const float px = c.x0 + t * dx - x, ph = c.h0 + t * dh - h;
  return std::sqrt(px * px + ph * ph);
}
}  // namespace

// An empty room (a wall at wall_mm_ and the floor below a camera 0.8 m up, looking level), and
// from fake_player_from_ on a standing figure 2.5 m away waving its right arm. The figure is a set
// of capsules; each pixel takes the front surface of the nearest one.
void NuiCamera::RenderScene(std::vector<rex::be_u16>& frame, u32 sequence) const {
  constexpr float kFocal = 585.f;
  constexpr float kCameraHeight = 800.f;
  const bool person = fake_player_from_ && sequence >= fake_player_from_;
  const float t = static_cast<float>(sequence) / 30.f;
  const float wave = 160.f * std::sin(t * 6.2831853f);
  // The figure walks in from the left over three seconds, then keeps swaying and stepping, so
  // the tracker's background model never absorbs it.
  const float since = person ? static_cast<float>(sequence - fake_player_from_) / 30.f : 0.f;
  const float walk_in = std::max(0.f, 1.f - since / 3.f);
  const float body_x = -1600.f * walk_in + 250.f * std::sin(since * 6.2831853f / 4.f);
  const float person_z = 2500.f + 200.f * std::sin(since * 6.2831853f / 5.f);
  const Capsule parts[] = {
      {0, 1600, 0, 1640, 105},                   // head
      {0, 1460, 0, 1540, 55},                    // neck
      {0, 1080, 0, 1380, 165},                   // torso
      {-190, 1400, -250, 1140, 48},              // left upper arm
      {-250, 1140, -270, 890, 44},               // left forearm
      {190, 1400, 360, 1560, 48},                // right upper arm, raised
      {360, 1560, 420 + wave, 1820, 44},         // right forearm, waving
      {-95, 1000, -105, 540, 75},                // left thigh
      {-105, 540, -110, 90, 60},                 // left shin
      {95, 1000, 105, 540, 75},                  // right thigh
      {105, 540, 110, 90, 60},                   // right shin
  };
  for (u32 v = 0; v < kFrameHeight; ++v) {
    // The floor, where it is nearer than the wall.
    float background = wall_mm_;
    if (v > kFrameHeight / 2) {
      const float floor_z = kCameraHeight * kFocal / static_cast<float>(v - kFrameHeight / 2);
      background = std::min(background, floor_z);
    }
    for (u32 u = 0; u < kFrameWidth; ++u) {
      float z = background;
      if (person) {
        const float x =
            (static_cast<float>(u) - kFrameWidth / 2.f) * person_z / kFocal - body_x;
        const float h =
            kCameraHeight - (static_cast<float>(v) - kFrameHeight / 2.f) * person_z / kFocal;
        for (const Capsule& part : parts) {
          const float d = CapsuleDistance(part, x, h);
          if (d < part.r) {
            z = std::min(z, person_z - std::sqrt(part.r * part.r - d * d));
          }
        }
      }
      frame[v * kFrameWidth + u] = LutIndexFromDepthMm(static_cast<u16>(std::clamp(z, 400.f, 8000.f)));
    }
  }
}

void NuiCamera::FeedThreadMain() {
  using clock = std::chrono::steady_clock;
  auto next = clock::now();
  std::vector<rex::be_u16> depth_frame(kFrameWidth * kFrameHeight);
  std::vector<u16> depth_mm(kFrameWidth * kFrameHeight);
  bool rendered_from_source = false;
  RenderScene(depth_frame, 0);
  for (;;) {
    KernelThread::CheckStop();
    next += std::chrono::microseconds(kDepthFramePeriodUs);
    const auto now = clock::now();
    if (next > now) {
      platform::SleepFor(std::chrono::duration_cast<std::chrono::milliseconds>(next - now));
    } else {
      next = now;
    }

    std::deque<PendingRequest> async, cancelled;
    PendingRequest depth{}, colour{};
    bool have_depth = false, have_colour = false;
    {
      std::lock_guard lock(mutex_);
      async.swap(async_);
      cancelled.swap(cancelled_);
      if (configured_ && !depth_.empty()) {
        depth = depth_.front();
        depth_.pop_front();
        have_depth = true;
      }
      if (configured_ && !colour_.empty()) {
        colour = colour_.front();
        colour_.pop_front();
        have_colour = true;
      }
    }
    for (const auto& request : async) {
      CompleteRequest(request, X_STATUS_SUCCESS, 0);
    }
    for (const auto& request : cancelled) {
      CompleteRequest(request, kStatusCancelled, 0);
    }
    const u64 stamp = std::max<u64>(Clock::GetGuestUptimeMillis(), 1);
    NuiCameraFrameSource* source = g_frame_source.load();
    if (have_depth) {
      if (source && source->RenderDepth(depth_sequence_ + 1, depth_mm.data())) {
        for (size_t i = 0; i < depth_mm.size(); ++i) {
          depth_frame[i] = LutIndexFromDepthMm(std::clamp<u16>(depth_mm[i], 400, 8000));
        }
        rendered_from_source = true;
      } else if (rendered_from_source ||
                 (fake_player_from_ && depth_sequence_ + 1 >= fake_player_from_)) {
        RenderScene(depth_frame, depth_sequence_ + 1);
        rendered_from_source = false;
      }
      std::memcpy(GuestPtr(depth.buffer), depth_frame.data(), kDepthFrameSize);
      rex::ppc::MarkGuestRangeWritten(depth.buffer, kDepthFrameSize);
      StoreU32(depth.request + kFrameSequenceOffset, ++depth_sequence_);
      StoreU64(depth.request + kFrameTimestampOffset, stamp);
      CompleteRequest(depth, X_STATUS_SUCCESS, depth.length);
      if (depth_sequence_ == 1 || depth_sequence_ % 900 == 0) {
        std::fprintf(stderr, "[nuicam] depth frame %u delivered\n", depth_sequence_);
      }
    }
    if (have_colour) {
      u8* bytes = GuestPtr(colour.buffer);
      const bool drawn = source && source->RenderColour(colour_sequence_ + 1, bytes, colour.length);
      if (colour_sequence_ == 0 || colour_sequence_ % 900 == 0) {
        std::fprintf(stderr, "[nuicam] colour frame %u buffer %08X length %u %s\n",
                     colour_sequence_ + 1, colour.buffer, colour.length,
                     drawn ? "drawn" : "black");
      }
      if (!drawn) {
        for (u32 i = 0; i + 1 < colour.length; i += 2) {
          bytes[i] = 0x10;      // black luma
          bytes[i + 1] = 0x80;  // neutral chroma
        }
      }
      rex::ppc::MarkGuestRangeWritten(colour.buffer, colour.length);
      StoreU32(colour.request + kFrameSequenceOffset, ++colour_sequence_);
      StoreU64(colour.request + kFrameTimestampOffset, stamp);
      CompleteRequest(colour, X_STATUS_SUCCESS, colour.length);
    }
  }
}

}  // namespace

}  // namespace xboxkrnl

void SetNuiCameraFrameSource(NuiCameraFrameSource* source) {
  xboxkrnl::g_frame_source.store(source);
}

namespace xboxkrnl {
u32 PsCamDeviceRequest_entry(u32 request_ptr) {
  return NuiCamera::Get().HandleRequest(request_ptr);
}

}  // namespace xboxkrnl
}  // namespace rex::kernel

REX_EXPORT(__imp__PsCamDeviceRequest, rex::kernel::xboxkrnl::PsCamDeviceRequest_entry)
