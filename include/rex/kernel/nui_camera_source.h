/**
 * @file        rex/kernel/nui_camera_source.h
 * @brief       Host-supplied frames for the emulated Kinect camera (PsCamDeviceRequest).
 *
 * The kernel's NUI camera has no sensor behind it. A title host can register a frame source to
 * supply what the camera streams: a depth image in millimetres and a colour image in YUV 4:2:2.
 * Without a source, or when a call returns false, the camera uses its built-in scene (an empty
 * room, plus the KP_NUI_FAKE_PLAYER figure when set) and black colour.
 *
 * Both calls run on the camera's feed thread at 30 Hz, so implementations must be thread safe
 * with respect to whatever else updates their state.
 */
#pragma once

#include <rex/platform.h>
#include <rex/types.h>

namespace rex::kernel {

constexpr u32 kNuiCameraWidth = 640;
constexpr u32 kNuiCameraHeight = 480;

class NuiCameraFrameSource {
 public:
  virtual ~NuiCameraFrameSource() = default;

  // Fills a 640x480 row-major image of distances in millimetres along the optical axis. Values
  // are clamped to the sensor range (400-8000 mm). Returns false to use the built-in scene.
  virtual bool RenderDepth(u32 sequence, u16* depth_mm) = 0;

  // Fills one 640x480 colour frame of length bytes. Kinect Party's runtime asks for 640*480 bytes:
  // the raw sensor image, one byte per pixel in a GRBG Bayer mosaic that the title demosaics on
  // the GPU. A 640*480*2 buffer is YUV 4:2:2 (Y0 U Y1 V). Returns false to send black.
  virtual bool RenderColour(u32 sequence, u8* out, u32 length) = 0;
};

// Registers the frame source the camera uses from its next frame on; nullptr restores the
// built-in scene. The source must outlive the camera or be unregistered first.
REX_KERNEL_API void SetNuiCameraFrameSource(NuiCameraFrameSource* source);

}  // namespace rex::kernel
