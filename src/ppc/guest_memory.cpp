#include <rex/ppc/guest_memory.h>

#include <algorithm>
#include <atomic>

namespace rex::ppc {

namespace detail {
alignas(64) u8 physical_dirty_pages[kDirtyPageCount + 1] = {};
}  // namespace detail

namespace {

/** Calls visit(entry) for each page of the range, stopping when it returns true. */
template <typename Visit>
bool ForEachPage(u32 physical_address, u32 length, Visit visit) {
  if (length == 0 || physical_address >= kFoldedPhysicalSize) {
    return false;
  }
  const u32 last = std::min<u64>(u64{physical_address} + length - 1, kFoldedPhysicalSize - 1);
  bool any = false;
  for (u32 page = physical_address >> kDirtyPageShift; page <= (last >> kDirtyPageShift); ++page) {
    any |= visit(std::atomic_ref<u8>(detail::physical_dirty_pages[page]));
  }
  return any;
}

}  // namespace

bool IsPhysicalDirty(u32 physical_address, u32 length) {
  return ForEachPage(physical_address, length,
                     [](std::atomic_ref<u8> entry) { return entry.load(std::memory_order_relaxed) != 0; });
}

bool TestAndClearPhysicalDirty(u32 physical_address, u32 length) {
  return ForEachPage(physical_address, length, [](std::atomic_ref<u8> entry) {
    // Only pages that are set are written, so clean pages stay shared in the cache.
    return entry.load(std::memory_order_relaxed) != 0 &&
           entry.exchange(0, std::memory_order_acquire) != 0;
  });
}

void ClearPhysicalDirty(u32 physical_address, u32 length) {
  ForEachPage(physical_address, length, [](std::atomic_ref<u8> entry) {
    if (entry.load(std::memory_order_relaxed) != 0) {
      entry.store(0, std::memory_order_relaxed);
    }
    return false;
  });
}

}  // namespace rex::ppc
