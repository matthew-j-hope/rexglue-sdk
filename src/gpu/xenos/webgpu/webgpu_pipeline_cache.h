/**
 * @file        gpu/xenos/webgpu/webgpu_pipeline_cache.h
 * @brief       Guest shader translation and render pipelines for the WebGPU backend
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <memory>
#include <unordered_map>

#include <rex/string/text.h>
#include <rex/xenos/register.h>

#include "gpu/xenos/pipeline/shader/spirv_translator.h"
#include "gpu/xenos/webgpu/webgpu_shader.h"

namespace rex::gpu::webgpu {

class WebGPUCommandProcessor;

/**
 * Owns the guest shaders and translates them with the shared SPIRVShaderTranslator, configured
 * for what WebGPU offers. Modification selection follows VulkanPipelineCache.
 */
class WebGPUPipelineCache {
 public:
  WebGPUPipelineCache(WebGPUCommandProcessor& command_processor,
                      const xenos::RegisterFile& register_file);
  ~WebGPUPipelineCache();

  bool Initialize();
  void Shutdown();

  WebGPUShader* LoadShader(xenos::ShaderType shader_type, const u32* host_address, u32 dword_count,
                           u64 data_hash);
  void AnalyzeShaderUcode(Shader& shader);

  SPIRVShaderTranslator::Modification GetCurrentVertexShaderModification(
      const Shader& shader, Shader::HostVertexShaderType host_vertex_shader_type,
      u32 interpolator_mask, bool ps_param_gen_used) const;
  /**
   * @param depth_float24_in_shader True when float24 depth (D24FS8) is converted or rounded by
   *        the pixel shader; the host keeps it in 0...0.5 like the Vulkan host render targets.
   */
  SPIRVShaderTranslator::Modification GetCurrentPixelShaderModification(
      const Shader& shader, u32 interpolator_mask, u32 param_gen_pos,
      xenos::reg::RB_DEPTHCONTROL normalized_depth_control, bool depth_float24_in_shader,
      bool depth_float24_rounded) const;

  /**
   * Translates the shaders if needed and creates their modules.
   *
   * @return False when a shader cannot be translated or Dawn rejects it.
   */
  bool TranslateShaders(WebGPUShader::WebGPUTranslation* vertex_shader,
                        WebGPUShader::WebGPUTranslation* pixel_shader);

  const SPIRVShaderTranslator& GetTranslator() const { return *shader_translator_; }

 private:
  bool TranslateAnalyzedShader(WebGPUShader::WebGPUTranslation& translation);

  WebGPUCommandProcessor& command_processor_;
  const xenos::RegisterFile& register_file_;
  bool clip_distance_supported_ = false;
  std::unique_ptr<SPIRVShaderTranslator> shader_translator_;
  string::StringBuffer ucode_disasm_buffer_;
  std::unordered_map<u64, std::unique_ptr<WebGPUShader>> shaders_;
  u32 modules_created_ = 0;
  u32 modules_rejected_ = 0;
};

}  // namespace rex::gpu::webgpu
