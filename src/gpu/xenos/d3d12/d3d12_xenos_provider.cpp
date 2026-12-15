/**
 * @file        gpu/xenos/d3d12/d3d12_xenos_provider.cpp
 * @brief       Provides the Direct3D 12 Xenos graphics driver to the graphics system
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/xenos_provider_module.h"
#include "gpu/xenos/host/d3d12/d3d12_provider.h"
#include "gpu/xenos/d3d12/d3d12_xenos_graphics_driver.h"

namespace rex::gpu::d3d12 {

struct D3D12XenosProviderTraits {
  using Driver = D3D12XenosGraphicsDriver;
  static constexpr std::string_view kDriverName = "d3d12";
  static constexpr std::string_view kModuleName = "rexgpu-xenos-d3d12";
  static Result<void> CheckAvailable() {
    if (!D3D12Provider::IsD3D12APIAvailable()) {
      return Err(ErrorCategory::kRuntime, "Direct3D 12 is not available");
    }
    return {};
  }
};

using D3D12XenosProvider = XenosProviderModule<D3D12XenosProviderTraits>;

}  // namespace rex::gpu::d3d12

REX_DECLARE_MODULE(rex::gpu::d3d12::D3D12XenosProvider)
