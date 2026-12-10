/**
 * @file        gpu/xenos/webgpu/webgpu_xenos_graphics_driver.h
 * @brief       Xenos GPU emulation on WebGPU (Dawn natively, the browser's WebGPU on the web)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <memory>

#include <rex/settings_registry.h>

#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/host/webgpu/webgpu_settings.h"
#include "gpu/xenos/xenos_graphics_driver_base.h"

namespace rex::gpu::webgpu {

class WebGPUXenosGraphicsDriver : public XenosGraphicsDriverBase {
 public:
  WebGPUXenosGraphicsDriver();
  ~WebGPUXenosGraphicsDriver() override;

  [[nodiscard]] Result<void> Initialize(IDriverContext& context) override;
  void Shutdown() override;

  const WebGPUSettings& GetWebGPUSettings() const { return webgpu_settings_; }

  std::string_view GetName() const override { return "webgpu"; }

 protected:
  void CreateProvider(bool with_presentation) override;

 private:
  std::unique_ptr<CommandProcessor> CreateCommandProcessor() override;

  WebGPUSettings webgpu_settings_;
  ISettingsRegistry* webgpu_registry_ = nullptr;
};

}  // namespace rex::gpu::webgpu
