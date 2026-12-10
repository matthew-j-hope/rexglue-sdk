/**
 * @file        kernel/nuiapi/nuiapi_exports.cpp
 * @brief       Implementation of the NuiApi (Xbox 360 Kinect) exports.
 *
 * The title's Kinect middleware (Sentient/NUISPEECH) resolves these by name from the NuiApi
 * system module. The emulation presents one sensor at a fixed position with one tracked user
 * standing in front of it, so the title's front end can start without a physical sensor.
 */

#include "kernel/nuiapi/nuiapi.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <rex/kernel/object/module_object.h>
#include <rex/kernel/title_runtime.h>
#include <rex/memory/mapped_ptr.h>
#include <rex/ppc/hook.h>
#include <rex/types.h>

namespace rex::kernel::nuiapi {

namespace {

constexpr u32 kNuiSkeletonCount = 6;
constexpr u32 kNuiSkeletonJointCount = 20;

constexpr u32 kSkeletonTracked = 2;
constexpr u32 kJointTracked = 2;

struct NuiVector4 {
  be_f32 x;
  be_f32 y;
  be_f32 z;
  be_f32 w;
};

/** Layout of NUI_SKELETON_DATA of the Kinect 1.x API, which the 360 XDK shares. */
struct NuiSkeletonData {
  be_u32 tracking_state;
  be_u32 tracking_id;
  be_u32 enrollment_index;
  be_u32 user_index;
  NuiVector4 position;
  NuiVector4 joints[kNuiSkeletonJointCount];
  be_u32 joint_tracking[kNuiSkeletonJointCount];
  be_u32 quality_flags;
};

struct NuiSkeletonFrame {
  be_i64 timestamp;
  be_u32 frame_number;
  be_u32 flags;
  NuiVector4 floor_clip_plane;
  NuiVector4 normal_to_gravity;
  NuiSkeletonData skeletons[kNuiSkeletonCount];
};

struct NuiImageFrame {
  be_i64 timestamp;
  be_u32 frame_number;
  be_u32 image_type;
  be_u32 resolution;
  be_u32 frame_texture;
  be_u32 frame_flags;
  be_u32 view_area[4];
};

struct NuiImageBuffer {
  be_u32 width;
  be_u32 height;
  be_u32 format;
  be_u32 pitch;
  u8 data[1];
};

struct NuiSensorState {
  u32 frame_number = 0;
  u32 skeleton_enabled = 0;
  u32 image_streams = 0;
  u32 depth_handle = 0;
  u32 color_handle = 0;
};

NuiSensorState g_sensor;

/** Big-endian skeleton joint positions in Kinect camera space, meters, y up, z forward. */
struct Joint {
  f32 x;
  f32 y;
  f32 z;
};

constexpr Joint kJoints[kNuiSkeletonJointCount] = {
    {0.00f, 0.95f, 2.00f},  // 0 hip center
    {0.00f, 1.12f, 2.00f},  // 1 spine
    {0.00f, 1.38f, 2.00f},  // 2 shoulder center
    {0.00f, 1.62f, 2.00f},  // 3 head
    {0.20f, 1.36f, 2.00f},  // 4 shoulder left
    {0.24f, 1.12f, 2.00f},  // 5 elbow left
    {0.26f, 0.92f, 2.00f},  // 6 wrist left
    {0.27f, 0.88f, 2.02f},  // 7 hand left
    {-0.20f, 1.36f, 2.00f}, // 8 shoulder right
    {-0.30f, 1.62f, 2.00f}, // 9 elbow right (arm raised)
    {-0.34f, 1.86f, 2.00f}, // 10 wrist right
    {-0.35f, 1.92f, 2.02f}, // 11 hand right (waving height)
    {0.11f, 0.92f, 2.00f},  // 12 hip left
    {0.12f, 0.52f, 2.00f},  // 13 knee left
    {0.12f, 0.10f, 2.00f},  // 14 ankle left
    {0.12f, 0.04f, 2.08f},  // 15 foot left
    {-0.11f, 0.92f, 2.00f}, // 16 hip right
    {-0.12f, 0.52f, 2.00f}, // 17 knee right
    {-0.12f, 0.10f, 2.00f}, // 18 ankle right
    {-0.12f, 0.04f, 2.08f}, // 19 foot right
};

u32 NextTimestamp100ns() {
  using namespace std::chrono;
  // 100 ns ticks since 1601-01-01, as the console reports them.
  static constexpr u64 kEpochOffset100ns = 116444736000000000ull;
  const auto now = system_clock::now().time_since_epoch();
  return static_cast<u32>((duration_cast<nanoseconds>(now).count() / 100 + kEpochOffset100ns) &
                          0xFFFFFFFFu);
}

void WriteVector(NuiVector4& out, f32 x, f32 y, f32 z, f32 w) {
  out.x = x;
  out.y = y;
  out.z = z;
  out.w = w;
}

// ---------------------------------------------------------------------------------------------
// NuiApi exports
// ---------------------------------------------------------------------------------------------

u32 NuiInitialize([[maybe_unused]] u32 flags) {
  static u32 calls = 0;
  if (calls++ < 4) {
    std::fprintf(stderr, "[nuiapi] NuiInitialize(0x%X)\n", flags);
  }
  return 0;
}

u32 NuiShutdown() {
  g_sensor = {};
  return 0;
}

u32 NuiGetSensorCount(MappedU32 count_ptr) {
  if (!count_ptr) {
    return 0x80070057u;
  }
  *count_ptr = 1;
  static u32 calls = 0;
  if (calls++ < 4) {
    std::fprintf(stderr, "[nuiapi] NuiGetSensorCount -> 1\n");
  }
  return 0;
}

u32 NuiCreateSensorByIndex([[maybe_unused]] u32 index, MappedU32 sensor_ptr) {
  if (!sensor_ptr) {
    return 0x80070057u;
  }
  // The flat 360 API addresses the single sensor by an opaque handle.
  *sensor_ptr = 1;
  return 0;
}

u32 NuiCreateSensorById([[maybe_unused]] MappedVoid id_ptr, MappedU32 sensor_ptr) {
  if (!sensor_ptr) {
    return 0x80070057u;
  }
  *sensor_ptr = 1;
  return 0;
}

u32 NuiSetDeviceStatusCallback([[maybe_unused]] MappedVoid callback,
                               [[maybe_unused]] MappedVoid context) {
  std::fprintf(stderr, "[nuiapi] NuiSetDeviceStatusCallback(cb=0x%08X ctx=0x%08X)\n",
               callback ? callback.GetGuestAddress() : 0,
               context ? context.GetGuestAddress() : 0);
  return 0;
}

u32 NuiGetDeviceSerialNumber(MappedVoid buffer) {
  if (buffer) {
    buffer.Zero(16);
    std::memcpy(buffer.GetHostPtr(), "0000000000000000", 16);
  }
  return 0;
}

u32 NuiGetVersionInfo([[maybe_unused]] MappedVoid buffer, [[maybe_unused]] u32 size) {
  return 0;
}

u32 NuiGetHardwareInfo([[maybe_unused]] MappedVoid buffer, [[maybe_unused]] u32 size) {
  return 0;
}

u32 NuiSkeletonTrackingEnable([[maybe_unused]] u32 sensor, [[maybe_unused]] u32 flags) {
  g_sensor.skeleton_enabled = 1;
  static u32 calls = 0;
  if (calls++ < 4) {
    std::fprintf(stderr, "[nuiapi] NuiSkeletonTrackingEnable(sensor=0x%X flags=0x%X)\n", sensor,
                 flags);
  }
  return 0;
}

u32 NuiSkeletonTrackingDisable([[maybe_unused]] u32 sensor) {
  g_sensor.skeleton_enabled = 0;
  return 0;
}

u32 NuiSkeletonGetNextFrame([[maybe_unused]] u32 timeout_ms, MappedVoid frame_ptr) {
  if (!frame_ptr) {
    return 0x80070057u;
  }
  auto* frame = static_cast<NuiSkeletonFrame*>(frame_ptr.GetHostPtr());
  std::memset(frame, 0, sizeof(*frame));
  frame->timestamp = static_cast<i64>(NextTimestamp100ns());
  frame->frame_number = ++g_sensor.frame_number;
  frame->floor_clip_plane = {0.0f, 1.0f, 0.0f, -0.02f};
  frame->normal_to_gravity = {0.0f, -1.0f, 0.0f, 0.0f};

  NuiSkeletonData& skeleton = frame->skeletons[0];
  skeleton.tracking_state = kSkeletonTracked;
  skeleton.tracking_id = 1;
  skeleton.enrollment_index = 0;
  skeleton.user_index = 0;
  WriteVector(skeleton.position, 0.0f, 0.95f, 2.0f, 1.0f);
  for (u32 i = 0; i < kNuiSkeletonJointCount; ++i) {
    WriteVector(skeleton.joints[i], kJoints[i].x, kJoints[i].y, kJoints[i].z, 1.0f);
    skeleton.joint_tracking[i] = kJointTracked;
  }
  static u32 calls = 0;
  if (calls++ < 8) {
    std::fprintf(stderr,
                 "[nuiapi] NuiSkeletonGetNextFrame #%u timeout=%u -> tracked user 0 count=%u\n",
                 calls, timeout_ms, g_sensor.skeleton_enabled);
  }
  return 0;
}

u32 NuiSkeletonSetTrackedSkeletons([[maybe_unused]] MappedVoid ids_ptr) {
  return 0;
}

u32 NuiSkeletonCalculateBoneOrientations([[maybe_unused]] MappedVoid skeleton,
                                         [[maybe_unused]] MappedVoid orientations) {
  if (orientations) {
    orientations.Zero(0x280);
  }
  return 0;
}

u32 NuiImageStreamOpen([[maybe_unused]] u32 image_type, [[maybe_unused]] u32 resolution,
                       [[maybe_unused]] u32 frame_flags, [[maybe_unused]] u32 frame_limit,
                       [[maybe_unused]] u32 next_frame_event, MappedU32 handle_ptr) {
  if (!handle_ptr) {
    return 0x80070057u;
  }
  *handle_ptr = ++g_sensor.image_streams | 0x100;
  static u32 calls = 0;
  if (calls++ < 8) {
    std::fprintf(stderr,
                 "[nuiapi] NuiImageStreamOpen(type=0x%X res=0x%X flags=0x%X limit=%u -> h=0x%X)\n",
                 image_type, resolution, frame_flags, frame_limit,
                 static_cast<u32>(*handle_ptr));
  }
  return 0;
}

u32 NuiImageStreamGetNextFrame([[maybe_unused]] u32 stream, [[maybe_unused]] u32 timeout_ms,
                               [[maybe_unused]] MappedVoid frame_ptr) {
  // Image streams are not emulated; report that no frame is available rather than handing the
  // title a texture it cannot read.
  static u32 calls = 0;
  if (calls++ < 8) {
    std::fprintf(stderr, "[nuiapi] NuiImageStreamGetNextFrame(stream=0x%X timeout=%u) -> E_FAIL\n",
                 stream, timeout_ms);
  }
  return 0x8007001Eu;  // E_FAIL
}

u32 NuiImageStreamReleaseFrame([[maybe_unused]] u32 stream, [[maybe_unused]] MappedVoid frame) {
  return 0;
}

u32 NuiImageStreamClose(MappedU32 stream_handle_ptr) {
  if (stream_handle_ptr) {
    *stream_handle_ptr = 0;
  }
  return 0;
}

u32 NuiImageStreamSetImageFrameFlags([[maybe_unused]] u32 stream, [[maybe_unused]] u32 flags) {
  return 0;
}

u32 NuiImageStreamGetImageFrameFlags([[maybe_unused]] u32 stream, MappedU32 flags_ptr) {
  if (flags_ptr) {
    *flags_ptr = 0;
  }
  return 0;
}

u32 NuiImageGetFramePixelFormat([[maybe_unused]] u32 image_type, [[maybe_unused]] u32 resolution,
                                MappedU32 format_ptr) {
  if (format_ptr) {
    *format_ptr = 2;  // NUI_IMAGE_PIXEL_FORMAT_DEPTH
  }
  return 0;
}

u32 NuiCameraElevationGetAngle(MappedU32 angle_ptr) {
  if (angle_ptr) {
    *angle_ptr = 0;
  }
  return 0;
}

u32 NuiCameraElevationSetAngle([[maybe_unused]] u32 angle) {
  return 0;
}

u32 NuiCameraElevationAutoTilt([[maybe_unused]] u32 angle) {
  return 0;
}

u32 NuiCameraElevationReverseAutoTilt() {
  return 0;
}

u32 NuiCameraElevationStopMovement() {
  return 0;
}

u32 NuiCameraElevationSetCallback([[maybe_unused]] MappedVoid callback,
                                  [[maybe_unused]] MappedVoid context) {
  return 0;
}

u32 NuiCameraTiltGetStatus(MappedVoid status_ptr) {
  if (status_ptr) {
    status_ptr.Zero(0x10);
  }
  return 0;
}

u32 NuiCameraTiltReportStatus([[maybe_unused]] MappedVoid status) {
  return 0;
}

u32 NuiCameraTiltSetCallback([[maybe_unused]] MappedVoid callback,
                             [[maybe_unused]] MappedVoid context) {
  return 0;
}

u32 NuiCameraGetTiltControllerType(MappedU32 type_ptr) {
  if (type_ptr) {
    *type_ptr = 0;
  }
  return 0;
}

u32 NuiCameraSetFlags([[maybe_unused]] u32 flags, [[maybe_unused]] MappedVoid context) {
  return 0;
}

u32 NuiCameraRememberFloor() {
  return 0;
}

u32 NuiCameraAdjustTilt([[maybe_unused]] u32 angle) {
  return 0;
}

u32 NuiTransformSkeletonToDepthImage(MappedVoid point_ptr, MappedU32 x_ptr, MappedU32 y_ptr,
                                     MappedU32 depth_ptr) {
  if (!point_ptr) {
    return 0x80070057u;
  }
  auto* point = static_cast<NuiVector4*>(point_ptr.GetHostPtr());
  const f32 x = point->x;
  const f32 y = point->y;
  const f32 z = point->z;
  // Pinhole projection into the 320x240 depth image of the Kinect 1.x camera.
  constexpr f32 kHorizontalFov = 1.0144686707507438f;
  constexpr f32 kVerticalFov = 0.78980943449644714f;
  const f32 depth = z * 1000.0f;
  const f32 px = (x / (z * std::tan(kHorizontalFov * 0.5f)) * 0.5f + 0.5f) * 320.0f;
  const f32 py = (y / (z * std::tan(kVerticalFov * 0.5f)) * 0.5f + 0.5f) * 240.0f;
  if (x_ptr) {
    *x_ptr = static_cast<u32>(px < 0.0f ? 0.0f : (px > 320.0f ? 320.0f : px));
  }
  if (y_ptr) {
    *y_ptr = static_cast<u32>(py < 0.0f ? 0.0f : (py > 240.0f ? 240.0f : py));
  }
  if (depth_ptr) {
    *depth_ptr = static_cast<u32>(depth < 0.0f ? 0.0f : depth);
  }
  return 0;
}

u32 NuiTransformSkeletonToDepthImageF(MappedVoid point_ptr, MappedVoid x_ptr, MappedVoid y_ptr) {
  if (!point_ptr) {
    return 0x80070057u;
  }
  auto* point = static_cast<NuiVector4*>(point_ptr.GetHostPtr());
  const f32 z = point->z;
  constexpr f32 kHorizontalFov = 1.0144686707507438f;
  constexpr f32 kVerticalFov = 0.78980943449644714f;
  if (x_ptr) {
    *static_cast<be_f32*>(x_ptr.GetHostPtr()) =
        point->x / (z * std::tan(kHorizontalFov * 0.5f));
  }
  if (y_ptr) {
    *static_cast<be_f32*>(y_ptr.GetHostPtr()) =
        point->y / (z * std::tan(kVerticalFov * 0.5f));
  }
  return 0;
}

u32 NuiTransformDepthImageToSkeleton([[maybe_unused]] u32 x, [[maybe_unused]] u32 y,
                                     [[maybe_unused]] u32 depth, MappedVoid point_ptr) {
  if (point_ptr) {
    point_ptr.Zero(16);
  }
  return 0;
}

u32 NuiTransformDepthImageToSkeletonF([[maybe_unused]] u32 x, [[maybe_unused]] u32 y,
                                      [[maybe_unused]] u32 depth, MappedVoid point_ptr) {
  if (point_ptr) {
    point_ptr.Zero(16);
  }
  return 0;
}

u32 NuiImageGetColorPixelCoordinatesFromDepthPixel([[maybe_unused]] u32 x,
                                                   [[maybe_unused]] u32 y,
                                                   MappedU32 color_x, MappedU32 color_y) {
  if (color_x) {
    *color_x = 0;
  }
  if (color_y) {
    *color_y = 0;
  }
  return 0;
}

u32 NuiImageGetColorPixelCoordinatesFromDepthPixelAtResolution(
    [[maybe_unused]] u32 x, [[maybe_unused]] u32 y, [[maybe_unused]] u32 resolution,
    MappedU32 color_x, MappedU32 color_y) {
  if (color_x) {
    *color_x = 0;
  }
  if (color_y) {
    *color_y = 0;
  }
  return 0;
}

u32 NuiImageGetDepthPixelCoordinatesFromColorPixel([[maybe_unused]] u32 x,
                                                   [[maybe_unused]] u32 y,
                                                   MappedU32 depth_x, MappedU32 depth_y) {
  if (depth_x) {
    *depth_x = 0;
  }
  if (depth_y) {
    *depth_y = 0;
  }
  return 0;
}

u32 NuiAudioArrayCalibrate() {
  return 0;
}

u32 NuiAudioArrayStart() {
  return 0;
}

u32 NuiAudioArrayStop() {
  return 0;
}

u32 NuiGetAudioSource(MappedU32 source_ptr) {
  if (source_ptr) {
    *source_ptr = 0;
  }
  return 0;
}

u32 NuiSetFrameEndEvent([[maybe_unused]] u32 event_handle, [[maybe_unused]] u32 frame_count) {
  return 0;
}

u32 NuiSkeletonGetTrackingState(MappedU32 state_ptr) {
  if (state_ptr) {
    *state_ptr = g_sensor.skeleton_enabled ? 1u : 0u;
  }
  return 0;
}

u32 NuiSkeletonRequestStream(MappedU32 handle_ptr) {
  if (handle_ptr) {
    *handle_ptr = 1;
  }
  return 0;
}

u32 NuiSkeletonReleaseStream([[maybe_unused]] u32 handle) {
  return 0;
}

u32 NuiSkeletonTrackingEnableEx([[maybe_unused]] u32 sensor, [[maybe_unused]] u32 flags,
                                [[maybe_unused]] u32 extra) {
  g_sensor.skeleton_enabled = 1;
  return 0;
}

u32 NuiSkeletonTrackingDisableEx([[maybe_unused]] u32 sensor) {
  g_sensor.skeleton_enabled = 0;
  return 0;
}

u32 NuiGetStatus(MappedU32 status_ptr) {
  if (status_ptr) {
    *status_ptr = 1;
  }
  static u32 calls = 0;
  if (calls++ < 4) {
    std::fprintf(stderr, "[nuiapi] NuiGetStatus -> 1\n");
  }
  return 0;
}

u32 NuiSensorGetStatus([[maybe_unused]] u32 sensor, MappedU32 status_ptr) {
  if (status_ptr) {
    *status_ptr = 1;
  }
  return 0;
}

u32 NuiSensorGetSerialNumber([[maybe_unused]] u32 sensor, MappedVoid buffer) {
  if (buffer) {
    buffer.Zero(16);
    std::memcpy(buffer.GetHostPtr(), "0000000000000000", 16);
  }
  return 0;
}

u32 NuiSensorGetInstanceId([[maybe_unused]] u32 sensor, MappedVoid buffer) {
  if (buffer) {
    buffer.Zero(16);
  }
  return 0;
}

u32 NuiSensorGetNuiCamera([[maybe_unused]] u32 sensor, MappedU32 camera_ptr) {
  if (camera_ptr) {
    *camera_ptr = 1;
  }
  return 0;
}

u32 NuiSensorGetNuiAudioArrayId([[maybe_unused]] u32 sensor, MappedU32 id_ptr) {
  if (id_ptr) {
    *id_ptr = 0;
  }
  return 0;
}

u32 NuiSensorGetStatusChangedEvent([[maybe_unused]] u32 sensor, MappedU32 event_ptr) {
  if (event_ptr) {
    *event_ptr = 0;
  }
  return 0;
}

u32 NuiSensorGetNuiMotor([[maybe_unused]] u32 sensor, MappedU32 motor_ptr) {
  if (motor_ptr) {
    *motor_ptr = 0;
  }
  return 0;
}

u32 NuiSensorGetLed([[maybe_unused]] u32 sensor, MappedU32 led_ptr) {
  if (led_ptr) {
    *led_ptr = 0;
  }
  return 0;
}

u32 NuiSensorSetLed([[maybe_unused]] u32 sensor, [[maybe_unused]] u32 led) {
  return 0;
}

u32 NuiSensorSetMotor([[maybe_unused]] u32 sensor, [[maybe_unused]] u32 motor) {
  return 0;
}

u32 NuiSensorGetAccelerometerValues([[maybe_unused]] u32 sensor, MappedVoid values_ptr) {
  if (values_ptr) {
    values_ptr.Zero(16);
    auto* values = static_cast<NuiVector4*>(values_ptr.GetHostPtr());
    WriteVector(*values, 0.0f, 0.0f, 0.0f, 0.0f);
  }
  return 0;
}

u32 NuiSensorSetAccelerometerValues([[maybe_unused]] u32 sensor,
                                    [[maybe_unused]] MappedVoid values) {
  return 0;
}

u32 NuiSensorGetSkeletonStream([[maybe_unused]] u32 sensor, MappedU32 handle_ptr) {
  if (handle_ptr) {
    *handle_ptr = 1;
  }
  return 0;
}

u32 NuiSensorGetDepthStream([[maybe_unused]] u32 sensor, MappedU32 handle_ptr) {
  if (handle_ptr) {
    *handle_ptr = 0;
  }
  return 0;
}

u32 NuiSensorGetColorStream([[maybe_unused]] u32 sensor, MappedU32 handle_ptr) {
  if (handle_ptr) {
    *handle_ptr = 0;
  }
  return 0;
}

u32 NuiSensorGetAudioStream([[maybe_unused]] u32 sensor, MappedU32 handle_ptr) {
  if (handle_ptr) {
    *handle_ptr = 0;
  }
  return 0;
}

}  // namespace

X_HANDLE CreateNuiApiModule(TitleRuntime& runtime) {
  return ModuleObject::CreateKernelModule(runtime, "xe:\\NuiApi");
}

}  // namespace rex::kernel::nuiapi

// -----------------------------------------------------------------------------------------------
// Export symbols the NuiApi table links against.
// -----------------------------------------------------------------------------------------------

#define REX_NUIAPI_EXPORT(name)                                                    \
  extern "C" void __imp__##name(PPCContext& __restrict ctx, u8* base) {            \
    rex::ppc::GuestToHostThunk<rex::kernel::nuiapi::name>(ctx, base);              \
  }

REX_NUIAPI_EXPORT(NuiInitialize)
REX_NUIAPI_EXPORT(NuiShutdown)
REX_NUIAPI_EXPORT(NuiGetSensorCount)
REX_NUIAPI_EXPORT(NuiCreateSensorByIndex)
REX_NUIAPI_EXPORT(NuiCreateSensorById)
REX_NUIAPI_EXPORT(NuiSetDeviceStatusCallback)
REX_NUIAPI_EXPORT(NuiGetDeviceSerialNumber)
REX_NUIAPI_EXPORT(NuiGetVersionInfo)
REX_NUIAPI_EXPORT(NuiGetHardwareInfo)
REX_NUIAPI_EXPORT(NuiSkeletonTrackingEnable)
REX_NUIAPI_EXPORT(NuiSkeletonTrackingDisable)
REX_NUIAPI_EXPORT(NuiSkeletonGetNextFrame)
REX_NUIAPI_EXPORT(NuiSkeletonSetTrackedSkeletons)
REX_NUIAPI_EXPORT(NuiSkeletonCalculateBoneOrientations)
REX_NUIAPI_EXPORT(NuiImageStreamOpen)
REX_NUIAPI_EXPORT(NuiImageStreamGetNextFrame)
REX_NUIAPI_EXPORT(NuiImageStreamReleaseFrame)
REX_NUIAPI_EXPORT(NuiImageStreamClose)
REX_NUIAPI_EXPORT(NuiImageStreamSetImageFrameFlags)
REX_NUIAPI_EXPORT(NuiImageStreamGetImageFrameFlags)
REX_NUIAPI_EXPORT(NuiImageGetFramePixelFormat)
REX_NUIAPI_EXPORT(NuiCameraElevationGetAngle)
REX_NUIAPI_EXPORT(NuiCameraElevationSetAngle)
REX_NUIAPI_EXPORT(NuiCameraElevationAutoTilt)
REX_NUIAPI_EXPORT(NuiCameraElevationReverseAutoTilt)
REX_NUIAPI_EXPORT(NuiCameraElevationStopMovement)
REX_NUIAPI_EXPORT(NuiCameraElevationSetCallback)
REX_NUIAPI_EXPORT(NuiCameraTiltGetStatus)
REX_NUIAPI_EXPORT(NuiCameraTiltReportStatus)
REX_NUIAPI_EXPORT(NuiCameraTiltSetCallback)
REX_NUIAPI_EXPORT(NuiCameraGetTiltControllerType)
REX_NUIAPI_EXPORT(NuiCameraSetFlags)
REX_NUIAPI_EXPORT(NuiCameraRememberFloor)
REX_NUIAPI_EXPORT(NuiCameraAdjustTilt)
REX_NUIAPI_EXPORT(NuiTransformSkeletonToDepthImage)
REX_NUIAPI_EXPORT(NuiTransformSkeletonToDepthImageF)
REX_NUIAPI_EXPORT(NuiTransformDepthImageToSkeleton)
REX_NUIAPI_EXPORT(NuiTransformDepthImageToSkeletonF)
REX_NUIAPI_EXPORT(NuiImageGetColorPixelCoordinatesFromDepthPixel)
REX_NUIAPI_EXPORT(NuiImageGetColorPixelCoordinatesFromDepthPixelAtResolution)
REX_NUIAPI_EXPORT(NuiImageGetDepthPixelCoordinatesFromColorPixel)
REX_NUIAPI_EXPORT(NuiAudioArrayCalibrate)
REX_NUIAPI_EXPORT(NuiAudioArrayStart)
REX_NUIAPI_EXPORT(NuiAudioArrayStop)
REX_NUIAPI_EXPORT(NuiGetAudioSource)
REX_NUIAPI_EXPORT(NuiSetFrameEndEvent)
REX_NUIAPI_EXPORT(NuiSkeletonGetTrackingState)
REX_NUIAPI_EXPORT(NuiSkeletonRequestStream)
REX_NUIAPI_EXPORT(NuiSkeletonReleaseStream)
REX_NUIAPI_EXPORT(NuiSkeletonTrackingEnableEx)
REX_NUIAPI_EXPORT(NuiSkeletonTrackingDisableEx)
REX_NUIAPI_EXPORT(NuiGetStatus)
REX_NUIAPI_EXPORT(NuiSensorGetStatus)
REX_NUIAPI_EXPORT(NuiSensorGetSerialNumber)
REX_NUIAPI_EXPORT(NuiSensorGetInstanceId)
REX_NUIAPI_EXPORT(NuiSensorGetNuiCamera)
REX_NUIAPI_EXPORT(NuiSensorGetNuiAudioArrayId)
REX_NUIAPI_EXPORT(NuiSensorGetStatusChangedEvent)
REX_NUIAPI_EXPORT(NuiSensorGetNuiMotor)
REX_NUIAPI_EXPORT(NuiSensorGetLed)
REX_NUIAPI_EXPORT(NuiSensorSetLed)
REX_NUIAPI_EXPORT(NuiSensorSetMotor)
REX_NUIAPI_EXPORT(NuiSensorGetAccelerometerValues)
REX_NUIAPI_EXPORT(NuiSensorSetAccelerometerValues)
REX_NUIAPI_EXPORT(NuiSensorGetSkeletonStream)
REX_NUIAPI_EXPORT(NuiSensorGetDepthStream)
REX_NUIAPI_EXPORT(NuiSensorGetColorStream)
REX_NUIAPI_EXPORT(NuiSensorGetAudioStream)

#undef REX_NUIAPI_EXPORT
