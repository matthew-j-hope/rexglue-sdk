/**
 * @file        gpu/xenos/null/null_xenos_provider.cpp
 * @brief       Provides the null Xenos graphics driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/xenos_provider_module.h"
#include "gpu/xenos/null/null_xenos_graphics_driver.h"

namespace rex::gpu::null {

struct NullXenosProviderTraits {
  using Driver = NullXenosGraphicsDriver;
  static constexpr std::string_view kDriverName = "null";
  static constexpr std::string_view kModuleName = "rexgpu-xenos-null";
};

using NullXenosProvider = XenosProviderModule<NullXenosProviderTraits>;

}  // namespace rex::gpu::null

REX_DECLARE_MODULE(rex::gpu::null::NullXenosProvider)
