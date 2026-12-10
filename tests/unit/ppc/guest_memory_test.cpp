/**
 * @file        tests/unit/ppc/guest_memory_test.cpp
 */

#include "rex_test.h"

#include <vector>

#include <rex/ppc/guest_memory.h>

using rex::ppc::FoldGuestAddress;

REX_TEST_CASE("FoldGuestAddress keeps addresses below 0xC0000000", "[ppc][guest_memory]") {
  CHECK(FoldGuestAddress(0x00000000u) == 0x00000000u);
  CHECK(FoldGuestAddress(0x40001234u) == 0x40001234u);
  CHECK(FoldGuestAddress(0x82000000u) == 0x82000000u);
  CHECK(FoldGuestAddress(0xA0000000u) == 0xA0000000u);
  CHECK(FoldGuestAddress(0xBFFFFFFFu) == 0xBFFFFFFFu);
}

REX_TEST_CASE("FoldGuestAddress folds the physical views onto 0xA0000000", "[ppc][guest_memory]") {
  CHECK(FoldGuestAddress(0xC0000000u) == 0xA0000000u);
  CHECK(FoldGuestAddress(0xC1234568u) == 0xA1234568u);
  CHECK(FoldGuestAddress(0xDFFFFFFFu) == 0xBFFFFFFFu);
  // The 0xE0000000 view starts at physical 0x1000.
  CHECK(FoldGuestAddress(0xE0000000u) == 0xA0001000u);
  CHECK(FoldGuestAddress(0xE1234568u) == 0xA1235568u);
  CHECK(FoldGuestAddress(0xFFFFEFFFu) == 0xBFFFFFFFu);
}

REX_TEST_CASE("Folded stores mark the dirty-page map", "[ppc][guest_memory]") {
  using namespace rex::ppc;
  ClearPhysicalDirty(0, kFoldedPhysicalSize);
  // Never dereferenced: only the returned offset is checked.
  u8* const base = nullptr;

  CHECK(FoldedStoreAddress(base, 0x40000000u, 4) == base + 0x40000000u);
  CHECK_FALSE(IsPhysicalDirty(0, kFoldedPhysicalSize));

  CHECK(FoldedStoreAddress(base, 0xC0003000u, 4) == base + 0xA0003000u);
  CHECK(IsPhysicalDirty(0x3000, 1));
  CHECK_FALSE(IsPhysicalDirty(0x2000, 0x1000));
  CHECK_FALSE(IsPhysicalDirty(0x4000, 0x1000));

  // A store over a page boundary marks both pages.
  FoldedStoreAddress(base, 0xA0005FFEu, 4);
  CHECK(IsPhysicalDirty(0x5000, 1));
  CHECK(IsPhysicalDirty(0x6000, 1));

  CHECK(TestAndClearPhysicalDirty(0x3000, 0x4000));
  CHECK_FALSE(IsPhysicalDirty(0, kFoldedPhysicalSize));
  CHECK_FALSE(TestAndClearPhysicalDirty(0x3000, 0x4000));

  // The 0xE0000000 view lands one page higher.
  FoldedStoreAddress(base, 0xE0000010u, 16);
  CHECK(TestAndClearPhysicalDirty(0x1000, 1));
  CHECK_FALSE(IsPhysicalDirty(0, 0x1000));

  // Ranges past the end of physical memory are cut, not overrun.
  FoldedStoreAddress(base, 0xBFFFFFFCu, 8);
  CHECK(IsPhysicalDirty(kFoldedPhysicalSize - 1, 0x100000));
  CHECK_FALSE(IsPhysicalDirty(kFoldedPhysicalSize, 1));
  ClearPhysicalDirty(0, kFoldedPhysicalSize);
  CHECK_FALSE(IsPhysicalDirty(0, kFoldedPhysicalSize));
}
