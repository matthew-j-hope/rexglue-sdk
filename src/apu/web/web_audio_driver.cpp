/**
 * @file        apu/web/web_audio_driver.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "apu/web/web_audio_driver.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <new>

#include <emscripten/em_asm.h>

#include <rex/apu/audio_driver.h>
#include <rex/logging/log_category.h>
#include <rex/driver.h>
#include <rex/driver_context.h>
#include <rex/driver_registration.h>

namespace rex::apu::web {

namespace {

// 48 kHz stereo. The pump keeps 43 ms queued at first; each underrun the page reports (a browser
// thread that woke late, often while the game loads) adds 11 ms up to 213 ms, and every 20 s
// without one takes 5 ms off again.
constexpr u32 kChannels = 2;
constexpr u32 kCapacity = 16384;
constexpr u32 kMinTarget = 2048;
constexpr u32 kMaxTarget = 10240;
constexpr u32 kTargetStep = 512;
constexpr u32 kChunk = 512;
constexpr auto kCalmPeriod = std::chrono::seconds(20);
constexpr u32 kHeaderWords = 16;
// The page's reader counts as gone when its heartbeat has not moved for this long.
constexpr u64 kReaderTimeoutMs = 500;

enum Word : u32 { kWrite = 0, kRead, kCapacityWord, kChannelsWord, kHeartbeat, kUnderruns, kRate };

std::unique_ptr<IDriver> CreateDriver() {
  return std::make_unique<WebAudioDriver>();
}

constexpr std::array<DriverRegistration, 1> kDrivers = {
    DriverRegistration{DriverType::kAudio, "web", {}, &CreateDriver}};

std::atomic_ref<u32> Word(u32* ring, u32 index) {
  return std::atomic_ref<u32>(ring[index]);
}

u64 NowMs() {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count());
}

}  // namespace

WebAudioDriver::~WebAudioDriver() {
  CloseDevice();
}

std::string_view WebAudioDriver::GetName() const {
  return "web";
}

Result<void> WebAudioDriver::Initialize(IDriverContext&) {
  // The ring is never freed: the page's worklet may read it until the process ends.
  const size_t bytes = kHeaderWords * sizeof(u32) + kCapacity * kChannels * sizeof(f32);
  auto* memory = new (std::align_val_t{64}) u8[bytes]();
  ring_ = reinterpret_cast<u32*>(memory);
  samples_ = reinterpret_cast<f32*>(memory + kHeaderWords * sizeof(u32));
  ring_[kCapacityWord] = kCapacity;
  ring_[kChannelsWord] = kChannels;
  return Ok();
}

void WebAudioDriver::Shutdown() {
  CloseDevice();
}

bool WebAudioDriver::ReaderAlive() const {
  const u32 heartbeat = Word(ring_, kHeartbeat).load(std::memory_order_acquire);
  const u64 now = NowMs();
  if (heartbeat != last_heartbeat_) {
    last_heartbeat_ = heartbeat;
    last_heartbeat_ms_ = now;
  }
  return heartbeat != 0 && now - last_heartbeat_ms_ < kReaderTimeoutMs;
}

Result<u32> WebAudioDriver::OpenDevice(u32, AudioFill fill) {
  CloseDevice();
  if (!ring_) {
    return Err<u32>(ErrorCategory::kPlatform, "the audio driver is not initialized");
  }
  if (!announced_) {
    // Tell the page where the ring is. Under Node there is no page: the device never opens.
    announced_ = true;
    EM_ASM(
        {
          if (typeof postMessage === "function" && typeof process === "undefined") {
            postMessage({rexAudio : {ring : $0, capacity : $1, channels : $2, rate : $3}});
          }
        },
        ring_, kCapacity, kChannels, kAudioSampleRate);
  }
  if (!ReaderAlive()) {
    return Err<u32>(ErrorCategory::kPlatform,
                    "the page is not playing audio yet (browsers start it on a click or key)");
  }
  fill_ = std::move(fill);
  // Start from an empty ring at the reader's position.
  Word(ring_, kWrite).store(Word(ring_, kRead).load(std::memory_order_acquire),
                            std::memory_order_release);
  stop_ = false;
  thread_ = std::thread([this] { Pump(); });
  return kChannels;
}

void WebAudioDriver::Pump() {
  scratch_.resize(kChunk * kChannels);
  u32 target = kMinTarget;
  u32 underruns = Word(ring_, kUnderruns).load(std::memory_order_relaxed);
  auto calm_since = std::chrono::steady_clock::now();
  while (!stop_.load(std::memory_order_relaxed)) {
    const u32 seen = Word(ring_, kUnderruns).load(std::memory_order_relaxed);
    const auto now = std::chrono::steady_clock::now();
    if (seen != underruns) {
      underruns = seen;
      calm_since = now;
      if (target < kMaxTarget) {
        target += kTargetStep;
        REXAPU_DEBUG("web audio: underrun, now buffering {} ms", target * 1000 / kAudioSampleRate);
      }
    } else if (now - calm_since > kCalmPeriod && target > kMinTarget) {
      target -= kTargetStep / 2;
      calm_since = now;
    }
    const u32 write = Word(ring_, kWrite).load(std::memory_order_relaxed);
    const u32 read = Word(ring_, kRead).load(std::memory_order_acquire);
    const u32 queued = write - read;
    if (queued >= target || queued > kCapacity) {
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
      continue;
    }
    const u32 frames = std::min(kChunk, target - queued);
    fill_(std::span<f32>(scratch_.data(), frames * kChannels), kChannels);
    for (u32 i = 0; i < frames; ++i) {
      const u32 at = (write + i) % kCapacity;
      samples_[at * kChannels] = scratch_[i * kChannels];
      samples_[at * kChannels + 1] = scratch_[i * kChannels + 1];
    }
    Word(ring_, kWrite).store(write + frames, std::memory_order_release);
  }
}

void WebAudioDriver::CloseDevice() {
  if (thread_.joinable()) {
    stop_ = true;
    thread_.join();
  }
  fill_ = nullptr;
}

bool WebAudioDriver::IsDeviceLost() const {
  return thread_.joinable() && !ReaderAlive();
}

std::string_view WebAudioProvider::GetName() const {
  return "rexapu-web";
}

Result<void> WebAudioProvider::Connect(IInterfaceFactory&) {
  rex::memory::SetTagName(rex::apu::kAPU, "APU");
  return Ok();
}

void WebAudioProvider::Disconnect() {}

Result<void> WebAudioProvider::Init() {
  return Ok();
}

void WebAudioProvider::Shutdown() {}

std::span<const DriverRegistration> WebAudioProvider::GetDrivers() const {
  return kDrivers;
}

}  // namespace rex::apu::web

REX_DECLARE_MODULE(rex::apu::web::WebAudioProvider)
