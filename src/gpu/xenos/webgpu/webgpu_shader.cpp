/**
 * @file        gpu/xenos/webgpu/webgpu_shader.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_shader.h"

#include <rex/logging/log_category.h>

#include "gpu/xenos/host/webgpu/webgpu_provider.h"

namespace rex::gpu::webgpu {

const wgpu::ShaderModule& WebGPUShader::WebGPUTranslation::GetOrCreateShaderModule(
    const WebGPUProvider& provider) {
  if (module_attempted_) {
    return shader_module_;
  }
  module_attempted_ = true;
  const std::vector<u8>& binary = GetTranslatedBinary();
  if (binary.empty() || (binary.size() & 3)) {
    module_error_ = "no SPIR-V";
    return shader_module_;
  }
  wgpu::ShaderSourceSPIRV source{};
  source.codeSize = static_cast<u32>(binary.size() / 4);
  source.code = reinterpret_cast<const u32*>(binary.data());
  // Guest shaders take derivatives (texture LOD) in control flow WGSL cannot prove uniform; the
  // result there is as undefined on the host as on the guest.
  wgpu::DawnShaderModuleSPIRVOptionsDescriptor spirv_options{};
  spirv_options.allowNonUniformDerivatives = true;
  source.nextInChain = &spirv_options;
  wgpu::ShaderModuleDescriptor descriptor{};
  descriptor.nextInChain = &source;
  // Parse errors come back in the compilation info; errors of the backend compile (Tint's output
  // rejected by the driver's SPIR-V or HLSL compiler) only reach an error scope. The present
  // thread uses the device too, so an error of its own could land here: harmless.
  const wgpu::Device& device = provider.GetDevice();
  device.PushErrorScope(wgpu::ErrorFilter::Validation);
  wgpu::ShaderModule module = device.CreateShaderModule(&descriptor);
  std::string scope_error;
  provider.Wait(device.PopErrorScope(
      wgpu::CallbackMode::WaitAnyOnly,
      [&scope_error](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView message) {
        if (type != wgpu::ErrorType::NoError) {
          scope_error.assign(message.data, message.length);
          if (scope_error.empty()) {
            scope_error = "unknown error";
          }
        }
      }));
  provider.Wait(module.GetCompilationInfo(
      wgpu::CallbackMode::WaitAnyOnly,
      [this](wgpu::CompilationInfoRequestStatus status, const wgpu::CompilationInfo* info) {
        if (status != wgpu::CompilationInfoRequestStatus::Success || !info) {
          module_error_ = "no compilation info";
          return;
        }
        for (size_t i = 0; i < info->messageCount; ++i) {
          const wgpu::CompilationMessage& message = info->messages[i];
          if (message.type == wgpu::CompilationMessageType::Error) {
            if (!module_error_.empty()) {
              module_error_ += "; ";
            }
            module_error_.append(message.message.data, message.message.length);
          }
        }
      }));
  if (module_error_.empty() && !scope_error.empty()) {
    module_error_ = std::move(scope_error);
  }
  const Shader& shader = GetShader();
  if (!module_error_.empty()) {
    REXGPU_WARN("WebGPU: {} shader {:016X} (modification {:016X}) rejected: {}",
                shader.GetType() == xenos::ShaderType::kVertex ? "vertex" : "pixel",
                shader.GetUcodeDataHash(), GetModification(), module_error_);
    return shader_module_;
  }
  shader_module_ = std::move(module);
  return shader_module_;
}

}  // namespace rex::gpu::webgpu
