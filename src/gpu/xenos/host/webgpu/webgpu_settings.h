/**
 * @file        gpu/xenos/host/webgpu/webgpu_settings.h
 * @brief       Settings of the WebGPU driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/setting.h>
#include <rex/types.h>

namespace rex::gpu::webgpu {

/** The WebGPU graphics driver owns one. */
class WebGPUSettings : public SettingOwner {
 public:
  WebGPUSettings() : SettingOwner("gpu.webgpu") {}

  REX_SETTING(std::string, backend, "vulkan",
              "Dawn backend: vulkan or d3d12 (Windows), empty for Dawn's choice",
              Allowed("", "vulkan", "d3d12"), kInitOnly);
  REX_SETTING(bool, validation, false, "Enable Dawn backend validation (slow)", kInitOnly);
  REX_SETTING(bool, use_dxc, false,
              "Compile D3D12 shaders with DXC, which needs dxcompiler.dll and dxil.dll next to the "
              "executable; FXC otherwise",
              kInitOnly);
  REX_SETTING(bool, allow_present_mode_immediate, false,
              "Allow the immediate present mode (may tear) when gpu.vsync is off");
};

}  // namespace rex::gpu::webgpu
