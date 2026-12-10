/**
 * @file        kernel/xboxkrnl/xboxkrnl_nui_mic.cpp
 * @brief       The Kinect microphone array: XamVoiceGetMicArrayAudioEx and the render driver tic.
 *
 * Protocol (reverse engineered from FMOD's Kinect "XMic" driver in Kinect Party):
 *
 *  XamVoiceGetMicArrayAudioEx(request, event) queues an asynchronous read and returns at once.
 *  The 0x68-byte request is big endian:
 *    +0x00 u32 size (0x68)
 *    +0x04 u32 buffer[5]  [0] processed mono, signed 16-bit, 256 samples at 16 kHz (0x200 bytes);
 *                         [1..4] the four raw array channels, 256 x 32-bit each (0x400 bytes)
 *    +0x18 u32 length[5]  bytes the caller wants in each buffer
 *    +0x2C u32 written[5] (filled in here)
 *    +0x40 u16 tic        render driver tic at which the frame completed
 *    +0x44 f32, +0x48 f32 beam angle and confidence (0 here)
 *    +0x64 u32 0x20       set by the caller
 *  When the frame is ready XAM fills the buffers and sets the KEVENT. Frames complete every
 *  16 ms = 3 render driver tics (256 samples at 48 kHz = 5.33 ms per tic), and the tics of
 *  consecutive frames must differ by exactly 3: FMOD resynchronises otherwise.
 *
 *  FMOD registers an echo cancellation client (XAudioRegisterRenderDriverMECClient, same
 *  {callback, context} block as XAudioRegisterRenderDriverClient) and drives its whole mic
 *  pipeline from that callback, once per tic. It starts streaming only when a completed frame
 *  carries a tic it latched in the callback (a multiple of 3), so each frame is completed before
 *  the callback of the same tic runs.
 *
 * This file keeps that clock on its own guest thread ("NUI Mic Array") and takes the audio from a
 * host NuiMicSource. Without a source the array is absent, as before.
 */

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

#include <rex/kernel/function_dispatcher.h>
#include <rex/kernel/nui_mic_source.h>
#include <rex/kernel/object/kernel_thread.h>
#include <rex/kernel/thread_registry.h>
#include <rex/kernel/thread_state.h>
#include <rex/kernel/title_runtime.h>
#include <rex/kernel/types/status.h>
#include <rex/platform/thread.h>
#include <rex/ppc/hook.h>
#include <rex/types.h>
#include "kernel/kernel.h"
#include "kernel/title_state.h"

namespace rex::kernel {
namespace xboxkrnl {

u32 KeSetEvent(u32 event_address, u32 increment, u32 wait);  // xboxkrnl_threading.cpp

namespace {

constexpr u32 kTicsPerFrame = 3;
constexpr std::chrono::nanoseconds kTicPeriod{5'333'333};  // 256 samples at 48 kHz
constexpr u32 kRequestBuffers = 5;
constexpr u32 kMecClientHandle = 0x414D0001;  // returned as the driver handle

std::atomic<NuiMicSource*> g_source{nullptr};
std::atomic<u32> g_tic{0};

struct Request {
  u32 request;
  u32 event;
};

struct MicArray {
  std::mutex mutex;
  std::deque<Request> pending;
  u32 mec_callback = 0;
  u32 mec_context = 0;
  bool thread_started = false;
  u32 frames = 0;
};
MicArray g_mic;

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

void CompleteRequest(const Request& r, u32 tic, const i16* samples) {
  for (u32 i = 0; i < kRequestBuffers; ++i) {
    const u32 buffer = LoadU32(r.request + 0x04 + i * 4);
    const u32 length = LoadU32(r.request + 0x18 + i * 4);
    u32 written = 0;
    if (buffer && length) {
      u8* out = GuestPtr(buffer);
      if (i == 0) {
        // Processed mono stream: big-endian signed 16-bit.
        const u32 n = std::min(length / 2, kNuiMicFrameSamples);
        for (u32 s = 0; s < n; ++s) {
          reinterpret_cast<rex::be_i16*>(out)[s] = samples[s];
        }
        written = n * 2;
      } else {
        // Raw array channels: the same signal as 32-bit samples (the processed stream is what
        // titles measure; the raw channels feed beamforming and echo cancellation).
        const u32 n = std::min(length / 4, kNuiMicFrameSamples);
        for (u32 s = 0; s < n; ++s) {
          reinterpret_cast<rex::be_i32*>(out)[s] = static_cast<i32>(samples[s]) << 16;
        }
        written = n * 4;
      }
    }
    StoreU32(r.request + 0x2C + i * 4, written);
  }
  StoreU16(r.request + 0x40, static_cast<u16>(tic));
  StoreU32(r.request + 0x44, 0);
  StoreU32(r.request + 0x48, 0);
  KeSetEvent(r.event, 0, 0);
}

void MicThreadMain() {
  using clock = std::chrono::steady_clock;
  std::vector<i16> samples(kNuiMicFrameSamples);
  auto next = clock::now();
  for (;;) {
    KernelThread::CheckStop();
    next += kTicPeriod;
    const auto now = clock::now();
    if (next > now) {
      platform::SleepFor(std::chrono::duration_cast<std::chrono::milliseconds>(next - now));
    } else if (now - next > std::chrono::milliseconds(200)) {
      next = now;  // fell far behind (debugger, load hitch): do not replay the backlog
    }
    const u32 tic = g_tic.fetch_add(1) + 1;

    if (tic % kTicsPerFrame == 0) {
      Request request{};
      bool have = false;
      {
        std::lock_guard lock(g_mic.mutex);
        if (!g_mic.pending.empty()) {
          request = g_mic.pending.front();
          g_mic.pending.pop_front();
          have = true;
        }
      }
      // Read every 16 ms whether or not a request is waiting, so the host buffer stays current.
      std::fill(samples.begin(), samples.end(), i16{0});
      if (NuiMicSource* source = g_source.load()) {
        source->Read(samples.data(), kNuiMicFrameSamples);
      }
      if (have) {
        CompleteRequest(request, tic, samples.data());
        if (++g_mic.frames == 1) {
          std::fprintf(stderr, "[nuimic] first microphone frame delivered\n");
        }
      }
    }

    u32 callback, context;
    {
      std::lock_guard lock(g_mic.mutex);
      callback = g_mic.mec_callback;
      context = g_mic.mec_context;
    }
    if (callback) {
      u64 args[] = {context};
      kernel::GetCurrentState().GetFunctionDispatcher()->Execute(
          KernelThread::GetCallingThread()->GetThreadState(), callback, args, std::size(args));
    }
  }
}

// Starts the clock thread once. Called with g_mic.mutex held.
void EnsureThreadLocked() {
  if (g_mic.thread_started) {
    return;
  }
  TitleRuntime* runtime = GetProcessRuntime();
  if (!runtime) {
    return;
  }
  auto thread = std::make_unique<KernelThread>(*runtime, 128 * 1024, 0, []() {
    MicThreadMain();
    return 0;
  });
  thread->SetName("NUI Mic Array");
  if (!runtime->GetThreadRegistry().Launch(std::move(thread))) {
    std::fprintf(stderr, "[nuimic] could not start the microphone thread\n");
    return;
  }
  g_mic.thread_started = true;
  std::fprintf(stderr, "[nuimic] microphone array started\n");
}

bool Present() {
  return g_source.load() != nullptr;
}

}  // namespace

// ---- XAM -------------------------------------------------------------------------------------

u32 XamVoiceGetMicArrayStatus_entry() {
  return Present() ? 1 : 0;
}

u32 XamVoiceGetMicArrayAudioEx_entry(u32 request_ptr, u32 event_ptr) {
  if (!Present()) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }
  if (!request_ptr || !event_ptr || LoadU32(request_ptr) < 0x4C) {
    return X_E_INVALIDARG;
  }
  std::lock_guard lock(g_mic.mutex);
  g_mic.pending.push_back({request_ptr, event_ptr});
  EnsureThreadLocked();
  return X_ERROR_SUCCESS;
}

// (status_ptr, count_ptr): bits 0-1 of the status report dropped frames. Never any here.
u32 XamVoiceGetMicArrayUnderrunStatus_entry(u32 status_ptr, u32 count_ptr) {
  if (status_ptr) StoreU32(status_ptr, 0);
  if (count_ptr) StoreU32(count_ptr, 0);
  return X_ERROR_SUCCESS;
}

// ---- XAudio render driver ---------------------------------------------------------------------

u32 XAudioGetRenderDriverTic_entry() {
  return g_tic.load();
}

u32 XAudioRegisterRenderDriverMECClient_entry(u32 callback_ptr, u32 driver_ptr) {
  if (!callback_ptr || !LoadU32(callback_ptr)) {
    return X_E_INVALIDARG;
  }
  std::lock_guard lock(g_mic.mutex);
  g_mic.mec_callback = LoadU32(callback_ptr);
  g_mic.mec_context = LoadU32(callback_ptr + 4);
  if (driver_ptr) StoreU32(driver_ptr, kMecClientHandle);
  if (Present()) {
    EnsureThreadLocked();
  }
  std::fprintf(stderr, "[nuimic] echo cancellation client %08X registered\n", g_mic.mec_callback);
  return X_ERROR_SUCCESS;
}

u32 XAudioUnregisterRenderDriverMECClient_entry([[maybe_unused]] u32 driver) {
  std::lock_guard lock(g_mic.mutex);
  g_mic.mec_callback = 0;
  g_mic.mec_context = 0;
  g_mic.pending.clear();
  return X_ERROR_SUCCESS;
}

// Copies the frame the render driver last played (the echo cancellation reference). The emulated
// array hears no game audio, so there is nothing to cancel; the caller's buffer is left as is.
u32 XAudioCaptureRenderDriverFrame_entry([[maybe_unused]] u32 driver, [[maybe_unused]] u32 buffer) {
  return X_ERROR_SUCCESS;
}

}  // namespace xboxkrnl

void SetNuiMicSource(NuiMicSource* source) {
  xboxkrnl::g_source.store(source);
}

}  // namespace rex::kernel

REX_EXPORT(__imp__XamVoiceGetMicArrayStatus, rex::kernel::xboxkrnl::XamVoiceGetMicArrayStatus_entry)
REX_EXPORT(__imp__XamVoiceGetMicArrayAudioEx,
           rex::kernel::xboxkrnl::XamVoiceGetMicArrayAudioEx_entry)
REX_EXPORT(__imp__XamVoiceGetMicArrayUnderrunStatus,
           rex::kernel::xboxkrnl::XamVoiceGetMicArrayUnderrunStatus_entry)
REX_EXPORT(__imp__XAudioGetRenderDriverTic, rex::kernel::xboxkrnl::XAudioGetRenderDriverTic_entry)
REX_EXPORT(__imp__XAudioRegisterRenderDriverMECClient,
           rex::kernel::xboxkrnl::XAudioRegisterRenderDriverMECClient_entry)
REX_EXPORT(__imp__XAudioUnregisterRenderDriverMECClient,
           rex::kernel::xboxkrnl::XAudioUnregisterRenderDriverMECClient_entry)
REX_EXPORT(__imp__XAudioCaptureRenderDriverFrame,
           rex::kernel::xboxkrnl::XAudioCaptureRenderDriverFrame_entry)
