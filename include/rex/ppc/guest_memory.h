/**
 * @file        ppc/guest_memory.h
 * @brief       Folded guest memory layout and the physical dirty-page map
 */

#pragma once

#include <algorithm>

#include <rex/platform.h>
#include <rex/types.h>

namespace rex::ppc {

/**
 * The folded layout keeps one copy of the 512 MiB physical memory, at 0xA0000000, for hosts that
 * cannot alias one memory under several addresses (WebAssembly). Recompiled code built with
 * REX_GUEST_MEMORY_FOLDED=1 folds the 0xC0000000 and 0xE0000000 views onto it; the 0xE0000000
 * view keeps its 0x1000 offset into physical memory. Addresses below 0xC0000000 are unchanged.
 *
 * Folded stores into physical memory also set an entry of the dirty-page map, one byte per 4 KiB
 * page. The map is how a host without page protection learns about CPU writes to memory the GPU
 * has cached. Code built without the folded layout never writes it.
 */
inline constexpr u32 kFoldedPhysicalBase = 0xA0000000u;
inline constexpr u32 kFoldedPhysicalSize = 0x20000000u;
inline constexpr u32 kDirtyPageShift = 12;
inline constexpr u32 kDirtyPageSize = 1u << kDirtyPageShift;
inline constexpr u32 kDirtyPageCount = kFoldedPhysicalSize >> kDirtyPageShift;

/** Returns the address a guest address has in the folded layout. */
constexpr u32 FoldGuestAddress(u32 address) {
  // Bit 29 tells 0xE0000000 from 0xC0000000; shifted right by 17 it is the 0x1000 offset.
  return address >= 0xC0000000u
             ? (address & (kFoldedPhysicalSize - 1)) + kFoldedPhysicalBase + ((address >> 17) & 0x1000u)
             : address;
}

namespace detail {
/**
 * One byte per physical page, 1 once a folded store has written it. The spare entry past the end
 * takes the last byte of a store that runs over the top of physical memory.
 */
REX_PPC_API extern u8 physical_dirty_pages[kDirtyPageCount + 1];
}  // namespace detail

/**
 * Returns the host address of a folded store of size bytes and marks the physical pages it
 * writes. Used by the recompiled-code store macros.
 */
inline u8* FoldedStoreAddress(u8* base, u32 address, u32 size) {
  const u32 folded = FoldGuestAddress(address);
  const u32 physical = folded - kFoldedPhysicalBase;
  if (physical < kFoldedPhysicalSize) {
    // Plain byte stores: they never read the entry, and a reader clears it with an exchange.
    volatile u8* pages = detail::physical_dirty_pages;
    pages[physical >> kDirtyPageShift] = 1;
    pages[(physical + size - 1) >> kDirtyPageShift] = 1;
  }
  return base + folded;
}

/**
 * Marks the physical pages a host write to a guest range touched, as a folded store would, so a
 * host without page protection sees it too. Only WebAssembly reads the map; elsewhere host writes
 * are found through write faults, and this does nothing.
 *
 * @param address Guest address of the write, in any view (ranges outside physical memory are
 *        ignored).
 * @param length Bytes written.
 */
inline void MarkGuestRangeWritten(u32 address, u32 length) {
#if REX_PLATFORM_EMSCRIPTEN
  if (!length) {
    return;
  }
  const u32 physical = FoldGuestAddress(address) - kFoldedPhysicalBase;
  if (physical >= kFoldedPhysicalSize) {
    return;
  }
  const u64 last = std::min<u64>(u64{physical} + length - 1, kFoldedPhysicalSize - 1);
  volatile u8* pages = detail::physical_dirty_pages;
  for (u64 page = physical >> kDirtyPageShift; page <= (last >> kDirtyPageShift); ++page) {
    pages[page] = 1;
  }
#else
  (void)address;
  (void)length;
#endif
}

/**
 * Tells whether any page of a physical range has been written since it was last cleared.
 *
 * @param physical_address Offset into physical memory, below 0x20000000.
 * @param length Bytes in the range; the range is cut at the end of physical memory.
 */
REX_PPC_API bool IsPhysicalDirty(u32 physical_address, u32 length);

/** Like IsPhysicalDirty, and clears every page of the range. */
REX_PPC_API bool TestAndClearPhysicalDirty(u32 physical_address, u32 length);

/** Clears every page of a physical range. */
REX_PPC_API void ClearPhysicalDirty(u32 physical_address, u32 length);

}  // namespace rex::ppc
