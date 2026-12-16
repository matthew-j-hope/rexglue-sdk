/**
 * @file        gpu/xenos/webgpu/webgpu_shader.h
 * @brief       Translated guest shaders as Dawn shader modules
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <memory>
#include <string>

#include <webgpu/webgpu_cpp.h>

#include "gpu/xenos/pipeline/shader/spirv.h"

namespace rex::gpu::webgpu {

class WebGPUProvider;

/**
 * A guest shader translated by SPIRVShaderTranslator. Each translation (modification) becomes a
 * shader module created from the SPIR-V; Dawn converts it with Tint.
 */
class WebGPUShader : public SPIRVShader {
 public:
  class WebGPUTranslation : public SPIRVTranslation {
   public:
    WebGPUTranslation(WebGPUShader& shader, u64 modification)
        : SPIRVTranslation(shader, modification) {}

    /**
     * Creates the shader module on the first call.
     *
     * @return The module, or null when Dawn rejects the SPIR-V (logged once).
     */
    const wgpu::ShaderModule& GetOrCreateShaderModule(const WebGPUProvider& provider);
    const wgpu::ShaderModule& GetShaderModule() const { return shader_module_; }
    /** The error Dawn gave for the module, empty when it was accepted. */
    const std::string& GetModuleError() const { return module_error_; }
    /** The module's WGSL cache key, 0 before GetOrCreateShaderModule. */
    u64 GetModuleKey() const { return module_key_; }
    /**
     * The module is being converted from SPIR-V in the background (browser, missing from the WGSL
     * cache): GetOrCreateShaderModule tries again on the next call.
     */
    bool IsModulePending() const { return module_pending_; }

   private:
    wgpu::ShaderModule shader_module_;
    bool module_attempted_ = false;
    bool module_pending_ = false;
    u64 module_key_ = 0;
    std::string module_error_;
  };

  WebGPUShader(xenos::ShaderType shader_type, u64 ucode_data_hash, const u32* ucode_dwords,
               size_t ucode_dword_count)
      : SPIRVShader(shader_type, ucode_data_hash, ucode_dwords, ucode_dword_count) {}

 protected:
  std::unique_ptr<Translation> CreateTranslationInstance(u64 modification) override {
    return std::make_unique<WebGPUTranslation>(*this, modification);
  }
};

}  // namespace rex::gpu::webgpu
