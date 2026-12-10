/**
 * @file        base/crash_web.cpp
 * @brief       Crash reporter platform layer for WebAssembly (Emscripten)
 *
 * WebAssembly has no signals: a fault (an out-of-bounds access, an unreachable) traps and ends the
 * module, and the host page reports it. So this layer installs nothing, and a report made from
 * C++ (std::terminate, a failed check) writes to stderr with the backtrace the runtime knows.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/platform.h>

#if REX_PLATFORM_EMSCRIPTEN

#include <signal.h>
#include <unistd.h>

#include <array>
#include <cstdlib>
#include <string_view>

#include <emscripten/emscripten.h>
#include <emscripten/heap.h>

#include <rex/platform/exception_handler.h>
#include <rex/platform/process.h>

#include "base/crash_report.h"
#include "base/logger.h"

namespace rex::platform {

namespace {

void WriteAll(int fd, std::string_view text) {
  while (!text.empty()) {
    const ssize_t written = write(fd, text.data(), text.size());
    if (written <= 0) {
      return;
    }
    text.remove_prefix(static_cast<size_t>(written));
  }
}

}  // namespace

u64 SignalPC(void* /*signal_context*/) {
  return 0;
}

void ReportFatalSignal(int /*signal_number*/, siginfo_t* /*info*/, void* /*signal_context*/) {}

namespace detail {

bool IsReadable(u64 address, u64 size) {
  // Linear memory has no protection: every byte below its current size reads.
  const u64 limit = emscripten_get_heap_size();
  return address < limit && size <= limit - address;
}

void WriteRaw(std::string_view text) {
  const int log_fd = log::GetLoggerInstance().GetCrashFD();
  for (const int fd : {STDERR_FILENO, log_fd}) {
    if (fd >= 0) {
      WriteAll(fd, text);
      WriteAll(fd, "\n");
    }
  }
}

std::string_view DescribeCode(u64 /*address*/, std::span<char> /*out*/) {
  return {};
}

void LogBacktrace() {
  // Code addresses are not readable from wasm; the JavaScript stack names the functions.
  std::array<char, 8192> stack{};
  const int length = emscripten_get_callstack(EM_LOG_C_STACK | EM_LOG_NO_PATHS, stack.data(),
                                              static_cast<int>(stack.size()));
  if (length > 0) {
    WriteRaw(std::string_view(stack.data(), static_cast<size_t>(length - 1)));
  }
}

[[nodiscard]] Result<void> InstallPlatform() {
  return Ok();
}

void UninstallPlatform() {}

}  // namespace detail

void PrepareThreadForCrash() {}

// The web has no signals, so these are never reached through a handler; they keep the POSIX
// exception handler code linkable.
void ForwardSignal(struct sigaction&, int signal_number, siginfo_t*, void*) {
  DieWithDefaultDisposition(signal_number);
}

[[noreturn]] void DieWithDefaultDisposition(int signal_number) {
  const std::string_view message = "fatal signal on the web build\n";
  [[maybe_unused]] auto written = ::write(STDERR_FILENO, message.data(), message.size());
  (void)signal_number;
  std::abort();
}

}  // namespace rex::platform

#endif  // REX_PLATFORM_EMSCRIPTEN
