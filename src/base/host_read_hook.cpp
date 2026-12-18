#include <rex/filesystem/host_read_hook.h>

#include <atomic>

namespace rex::filesystem {

namespace {
std::atomic<HostReadHook> g_host_read_hook{nullptr};
}  // namespace

void SetHostReadHook(HostReadHook hook) {
  g_host_read_hook.store(hook, std::memory_order_release);
}

HostReadHook GetHostReadHook() {
  return g_host_read_hook.load(std::memory_order_acquire);
}

}  // namespace rex::filesystem
