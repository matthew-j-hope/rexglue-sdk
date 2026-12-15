/**
 * @file        gpu/xenos/webgpu/webgpu_xenos_provider.cpp
 * @brief       Module providing the WebGPU Xenos driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/xenos_provider_module.h"
#include "gpu/xenos/webgpu/webgpu_xenos_graphics_driver.h"

namespace rex::gpu::webgpu {

struct WebGPUXenosProviderTraits {
  using Driver = WebGPUXenosGraphicsDriver;
  static constexpr std::string_view kDriverName = "webgpu";
  static constexpr std::string_view kModuleName = "rexgpu-xenos-webgpu";
};

using WebGPUXenosProvider = XenosProviderModule<WebGPUXenosProviderTraits>;

}  // namespace rex::gpu::webgpu

REX_DECLARE_MODULE(rex::gpu::webgpu::WebGPUXenosProvider)
