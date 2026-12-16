// SPIR-V to WGSL with Tint, for the browser build. Thread-safe; each call is independent.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace rex::tint_web {

// Converts a SPIR-V module to WGSL with the options tools/web/build_wgsl_cache.py passes to
// tint.exe (non-uniform derivatives allowed, no unreachable-code warning). On failure returns
// false and sets error.
bool SpirvToWgsl(const uint32_t* words, size_t word_count, std::string& wgsl, std::string& error);

}  // namespace rex::tint_web
