/**
 * @file        apu/web/web_audio_driver.h
 * @brief       The browser audio driver and the rexapu-web provider (private to the module)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <atomic>
#include <thread>
#include <vector>

#include <rex/apu/audio_driver.h>
#include <rex/driver_context.h>
#include <rex/driver_registration.h>
#include <rex/driver_module.h>

namespace rex::apu::web {

/**
 * Plays through the page. The driver owns a ring of 48 kHz stereo f32 frames in wasm memory and
 * posts {rexAudio: {ring, capacity, channels, rate}} to the page once; the page's AudioWorklet
 * (shared memory, no wasm calls) reads it. A thread keeps the ring filled ahead of the reader.
 *
 * Ring header, u32 words: 0 write frame (driver), 1 read frame (page), 2 capacity in frames,
 * 3 channels, 4 heartbeat (the page adds one per render quantum), 5 underruns (page), 6 the page's
 * sample rate, 7 reserved; the samples follow at byte 64. The device counts as open only while
 * the heartbeat moves: a page whose AudioContext has not started yet (browsers start audio on the
 * first click or key) makes OpenDevice fail, and the audio system mixes on its timer and retries.
 */
class WebAudioDriver final : public IAudioDriver {
 public:
  ~WebAudioDriver() override;
  std::string_view GetName() const override;
  [[nodiscard]] Result<void> Initialize(IDriverContext& context) override;
  void Shutdown() override;

  [[nodiscard]] Result<u32> OpenDevice(u32 channels, AudioFill fill) override;
  void CloseDevice() override;
  bool IsDeviceLost() const override;

 private:
  bool ReaderAlive() const;
  void Pump();

  u32* ring_ = nullptr;
  f32* samples_ = nullptr;
  bool announced_ = false;
  mutable u32 last_heartbeat_ = 0;
  mutable u64 last_heartbeat_ms_ = 0;
  AudioFill fill_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::vector<f32> scratch_;
};

/** The module that registers the browser audio driver under the name "web". */
class WebAudioProvider final : public IModule, public IDriverModule {
 public:
  REX_MODULE_SERVES(::rex::IDriverModule)

  std::string_view GetName() const override;
  [[nodiscard]] Result<void> Connect(IInterfaceFactory& factory) override;
  void Disconnect() override;
  [[nodiscard]] Result<void> Init() override;
  void Shutdown() override;
  IInterface* QueryInterface(std::string_view name, u32 version) override {
    return FindModuleInterface<IDriverModule>(*this, name, version);
  }
  std::span<const DriverRegistration> GetDrivers() const override;
};

}  // namespace rex::apu::web
