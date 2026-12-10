/**
 * @file        base/memory_web.cpp
 * @brief       Host virtual memory on WebAssembly (Emscripten)
 *
 * A wasm module has one linear memory, with no page protection and no aliased views. The guest
 * address space uses the folded layout (rex/ppc/guest_memory.h): guest addresses below 0xC0000000
 * are the linear memory addresses themselves, and the Emscripten heap, stack and data start at
 * 0xC0000000. So guest memory always exists, and these functions only keep the guarantees the
 * guest heaps rely on:
 *
 * - Committing returns the address. Protection is not enforced; the guest heaps keep their own
 *   protection records, which is what the title sees.
 * - Decommitting or releasing zeroes the range, as a fresh commit reads zeros on the console.
 * - There are no file mappings, so the guest address space never asks for one here.
 *
 * Writes the GPU must see are found through the folded layout's dirty-page map rather than
 * through write-protection faults.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/platform.h>

#if REX_PLATFORM_EMSCRIPTEN

#include <cstring>
#include <filesystem>
#include <string_view>

#include <rex/logging/log_category.h>
#include <rex/memory/virtual_memory.h>

namespace rex::memory {

namespace {

/** The first linear memory address that belongs to the Emscripten runtime, not the guest. */
constexpr uintptr_t kGuestLimit = 0xC0000000u;

bool IsGuestRange(const void* base_address, size_t length) {
  const auto address = reinterpret_cast<uintptr_t>(base_address);
  return address < kGuestLimit && length <= kGuestLimit - address;
}

}  // namespace

size_t GetPageSize() {
  // The guest heaps' own granularity. Linear memory has no smaller host page to honour, and the
  // 0xE0000000 view offset is applied by the folded layout, not by host pages.
  return 0x1000;
}

size_t GetAllocationGranularity() {
  return GetPageSize();
}

bool IsWritableExecutableMemorySupported() {
  return false;
}

void* AllocFixed(void* base_address, size_t length, [[maybe_unused]] AllocationType allocation_type,
                 [[maybe_unused]] PageAccess access) {
  if (!IsGuestRange(base_address, length)) {
    REXSYS_ERROR("AllocFixed({}, 0x{:X}): only guest ranges below 0xC0000000 exist on the web",
                 base_address, length);
    return nullptr;
  }
  if (!base_address) {
    // Guest page 0 is linear address 0, which this function cannot return as success. Callers
    // only test the result, so hand back the first byte past the range instead.
    return reinterpret_cast<void*>(static_cast<uintptr_t>(length ? length : 1));
  }
  return base_address;
}

bool DeallocFixed(void* base_address, size_t length,
                  [[maybe_unused]] DeallocationType deallocation_type) {
  if (!IsGuestRange(base_address, length)) {
    return false;
  }
  if (length) {
    std::memset(base_address, 0, length);
  }
  return true;
}

bool Protect([[maybe_unused]] void* base_address, [[maybe_unused]] size_t length,
             [[maybe_unused]] PageAccess access, PageAccess* out_old_access) {
  if (out_old_access) {
    *out_old_access = PageAccess::kReadWrite;
  }
  return true;
}

bool QueryProtect(void* base_address, size_t& length, PageAccess& access_out) {
  const auto address = reinterpret_cast<uintptr_t>(base_address);
  if (address >= kGuestLimit) {
    length = 0;
    access_out = PageAccess::kNoAccess;
    return false;
  }
  length = kGuestLimit - address;
  access_out = PageAccess::kReadWrite;
  return true;
}

FileMappingHandle CreateFileMappingHandle([[maybe_unused]] const std::filesystem::path& path,
                                          [[maybe_unused]] size_t length,
                                          [[maybe_unused]] PageAccess access,
                                          [[maybe_unused]] bool commit) {
  return kFileMappingHandleInvalid;
}

std::filesystem::path CreateFileMappingName(std::string_view prefix) {
  return std::filesystem::path(std::string(prefix));
}

void RemoveStaleFileMappings([[maybe_unused]] std::string_view prefix) {}

void CloseFileMappingHandle([[maybe_unused]] FileMappingHandle handle,
                            [[maybe_unused]] const std::filesystem::path& path) {}

void* MapFileView([[maybe_unused]] FileMappingHandle handle, [[maybe_unused]] void* base_address,
                  [[maybe_unused]] size_t length, [[maybe_unused]] PageAccess access,
                  [[maybe_unused]] size_t file_offset) {
  return nullptr;
}

bool UnmapFileView([[maybe_unused]] FileMappingHandle handle, [[maybe_unused]] void* base_address,
                   [[maybe_unused]] size_t length) {
  return false;
}

}  // namespace rex::memory

#endif  // REX_PLATFORM_EMSCRIPTEN
