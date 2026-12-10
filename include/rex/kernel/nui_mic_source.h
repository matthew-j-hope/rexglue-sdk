/**
 * @file        rex/kernel/nui_mic_source.h
 * @brief       Host-supplied audio for the emulated Kinect microphone array.
 *
 * Kinect titles read the sensor's four-microphone array through XamVoiceGetMicArrayAudioEx, an
 * asynchronous request that XAM completes every 16 ms (256 samples at 16 kHz) in step with the
 * audio render driver's 5.33 ms tic. FMOD's Kinect driver ("XMic") also registers an echo
 * cancellation client (XAudioRegisterRenderDriverMECClient) that it expects to be called every
 * tic. The kernel emulates that clock and protocol; the host only supplies samples.
 *
 * Without a source the array reports itself absent (XamVoiceGetMicArrayStatus returns 0), as
 * before, so titles that do not need a microphone see no change.
 */
#pragma once

#include <rex/platform.h>
#include <rex/types.h>

namespace rex::kernel {

constexpr u32 kNuiMicSampleRate = 16000;
constexpr u32 kNuiMicFrameSamples = 256;  // one array frame, 16 ms

class NuiMicSource {
 public:
  virtual ~NuiMicSource() = default;

  // Fills `count` mono samples at 16 kHz, signed 16-bit, host byte order. Called on the kernel's
  // mic thread every 16 ms. Returns the number of samples written; the rest are sent as silence.
  virtual u32 Read(i16* samples, u32 count) = 0;
};

// Registers the source the microphone array reads from; nullptr makes the array absent again.
// Register before the title starts its audio (for example from OnTitleLaunch). The source must
// outlive the runtime or be unregistered first.
REX_KERNEL_API void SetNuiMicSource(NuiMicSource* source);

}  // namespace rex::kernel
