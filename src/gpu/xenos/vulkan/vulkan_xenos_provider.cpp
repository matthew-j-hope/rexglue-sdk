/**
 * @file        gpu/xenos/vulkan/vulkan_xenos_provider.cpp
 * @brief       Module providing the Vulkan Xenos driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/xenos_provider_module.h"
#include "gpu/xenos/vulkan/vulkan_xenos_graphics_driver.h"

namespace rex::gpu::vulkan {

struct VulkanXenosProviderTraits {
  using Driver = VulkanXenosGraphicsDriver;
  static constexpr std::string_view kDriverName = "vulkan";
  static constexpr std::string_view kModuleName = "rexgpu-xenos-vulkan";
};

using VulkanXenosProvider = XenosProviderModule<VulkanXenosProviderTraits>;

}  // namespace rex::gpu::vulkan

REX_DECLARE_MODULE(rex::gpu::vulkan::VulkanXenosProvider)
