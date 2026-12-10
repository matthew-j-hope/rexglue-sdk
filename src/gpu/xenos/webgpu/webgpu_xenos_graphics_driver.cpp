/**
 * @file        gpu/xenos/webgpu/webgpu_xenos_graphics_driver.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_xenos_graphics_driver.h"

#include <format>

#include <rex/driver_context.h>
#include <rex/settings_registry.h>

#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/webgpu/webgpu_command_processor.h"

namespace rex::gpu::webgpu {

WebGPUXenosGraphicsDriver::WebGPUXenosGraphicsDriver() = default;

WebGPUXenosGraphicsDriver::~WebGPUXenosGraphicsDriver() {
  Shutdown();
}

Result<void> WebGPUXenosGraphicsDriver::Initialize(IDriverContext& context) {
  if (webgpu_registry_ != nullptr) {
    return Ok();
  }
  if (auto base = XenosGraphicsDriverBase::Initialize(context); !base) {
    return base;
  }
  if (auto registered = context.GetSettingsRegistry().Register(webgpu_settings_); !registered) {
    XenosGraphicsDriverBase::Shutdown();
    return Err(ErrorCategory::kConfig,
               std::format("gpu.webgpu settings: {}", registered.error().message));
  }
  webgpu_registry_ = &context.GetSettingsRegistry();
  return Ok();
}

void WebGPUXenosGraphicsDriver::Shutdown() {
  XenosGraphicsDriverBase::Shutdown();
  if (webgpu_registry_ != nullptr) {
    webgpu_registry_->Unregister(webgpu_settings_);
    webgpu_registry_ = nullptr;
  }
}

void WebGPUXenosGraphicsDriver::CreateProvider(bool with_presentation) {
  provider_ = WebGPUProvider::Create(with_presentation, webgpu_settings_);
}

std::unique_ptr<CommandProcessor> WebGPUXenosGraphicsDriver::CreateCommandProcessor() {
  return std::make_unique<WebGPUCommandProcessor>(this, title_info_, *physical_memory_,
                                                  *write_watch_, *guest_interrupts_);
}

}  // namespace rex::gpu::webgpu
