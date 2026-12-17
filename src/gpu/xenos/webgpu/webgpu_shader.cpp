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

#include <string_view>

#include <xxhash.h>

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
  // Parse and backend-compile errors (Tint's output rejected by the driver's SPIR-V or HLSL
  // compiler) reach this error scope. The present thread uses the device too, so an error of its
  // own could land here: harmless, it is only logged.
  const wgpu::Device& device = provider.GetDevice();
  device.PushErrorScope(wgpu::ErrorFilter::Validation);
  // Guest shaders take derivatives (texture LOD) in control flow WGSL cannot prove uniform; the
  // result there is as undefined on the host as on the guest.
  // The WGSL cache key: what was translated, not the SPIR-V bytes (see CreateSPIRVModule). Bump
  // kTranslationVersion when the translator's output changes, so stale cache entries miss.
  static constexpr u64 kTranslationVersion = 3;
  // Fragment shaders with memexport alone: 4 since their registers may start from a per-pixel
  // zero (SPIRVShaderTranslator::IsFragmentMemExportRegisterZeroPerPixel); the other modules
  // keep their cache entries.
  static constexpr u64 kFragmentMemExportTranslationVersion = 4;
  const bool fragment_memexport = GetShader().GetType() == xenos::ShaderType::kPixel &&
                                  GetShader().GetMemExportEMWritten();
  const u64 key_data[] = {fragment_memexport ? kFragmentMemExportTranslationVersion
                                             : kTranslationVersion,
                          GetShader().GetUcodeDataHash(),
                          u64(GetShader().GetType()), GetModification()};
  const u64 cache_key = XXH3_64bits(key_data, sizeof(key_data)) | 1;
  module_key_ = cache_key;
  bool pending = false;
  wgpu::ShaderModule module = provider.CreateSPIRVModule(
      nullptr, reinterpret_cast<const u32*>(binary.data()), binary.size() / 4, true, cache_key,
      &pending);
  if (!module) {
    device.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous,
                         [](wgpu::PopErrorScopeStatus, wgpu::ErrorType, wgpu::StringView) {});
    module_pending_ = pending;
    if (pending) {
      // Ask again next time.
      module_attempted_ = false;
      module_error_ = "converting";
    } else {
      module_error_ = "not in the WGSL cache";
    }
    return shader_module_;
  }
  module_pending_ = false;
  // Don't wait for the module's validation (a GPU-process round trip per shader in the browser,
  // about 25 ms): a module the backend rejects fails its pipeline creation, which reports it. The
  // error is still logged here when it arrives.
  const Shader& shader = GetShader();
  const bool vertex = shader.GetType() == xenos::ShaderType::kVertex;
  const u64 hash = shader.GetUcodeDataHash();
  const u64 modification = GetModification();
  device.PopErrorScope(
      wgpu::CallbackMode::AllowProcessEvents,
      [vertex, hash, modification](wgpu::PopErrorScopeStatus, wgpu::ErrorType type,
                                   wgpu::StringView message) {
        if (type != wgpu::ErrorType::NoError) {
          REXGPU_WARN("WebGPU: {} shader {:016X} (modification {:016X}) rejected: {}",
                      vertex ? "vertex" : "pixel", hash, modification,
                      std::string_view(message.data, message.length));
        }
      });
  shader_module_ = std::move(module);
  return shader_module_;
}

}  // namespace rex::gpu::webgpu
