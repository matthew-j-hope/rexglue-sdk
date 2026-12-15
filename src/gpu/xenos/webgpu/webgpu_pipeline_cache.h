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
#include <string>
#include <map>
#include <unordered_map>
#include <tuple>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include <rex/string/text.h>
#include <rex/xenos/register.h>

#include "gpu/xenos/pipeline/shader/spirv_translator.h"
#include "gpu/xenos/primitive_processor.h"
#include "gpu/xenos/webgpu/webgpu_render_target_cache.h"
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

  /** Bind group layout of a shader's textures and samplers, with placeholder bindings. */
  struct TextureLayout {
    wgpu::BindGroupLayout layout;
    /** Placeholder textures and a point sampler until there is a texture cache. */
    wgpu::BindGroup placeholder_bind_group;
  };
  /** Placeholder (opaque white) view for a texture binding without a texture. */
  const wgpu::TextureView& GetPlaceholderView(xenos::FetchOpDimension dimension) const {
    switch (dimension) {
      case xenos::FetchOpDimension::k3DOrStacked:
        return placeholder_view_3d_;
      case xenos::FetchOpDimension::kCube:
        return placeholder_view_cube_;
      default:
        return placeholder_view_2d_array_;
    }
  }

  /** Group 0: the shared memory. */
  const wgpu::BindGroupLayout& GetSharedMemoryLayout() const { return shared_memory_layout_; }
  /** Group 1: the constant buffers, all with dynamic offsets. */
  const wgpu::BindGroupLayout& GetConstantsLayout() const { return constants_layout_; }
  const wgpu::BindGroupLayout& GetSharedMemoryMemExportLayout() const {
    return shared_memory_memexport_layout_;
  }
  const wgpu::BindGroupLayout& GetSharedMemoryComputeLayout() const {
    return shared_memory_compute_layout_;
  }
  /** Whether the pixel shader writes memexport, to the second shared memory binding. */
  bool IsPixelMemExport(const WebGPUShader::WebGPUTranslation* pixel_shader) const;
  /**
   * The compute pipeline running a vertex shader translated as kMemExportCompute, with the
   * shared memory writable at binding 0, the constants and the vertex textures.
   */
  wgpu::ComputePipeline GetMemExportComputePipeline(WebGPUShader::WebGPUTranslation* vertex_shader,
                                                    const TextureLayout*& vertex_textures_out);

  /**
   * Returns the render pipeline for the current registers and the translated shaders, creating it
   * if needed, and the texture layouts of groups 2 and 3.
   *
   * @param pixel_shader Null to rasterize without a pixel shader (depth only).
   * @return Null when the state cannot be drawn on WebGPU, or while its pipeline is still being
   *         created in the background (IsLastPipelinePending).
   */
  wgpu::RenderPipeline ConfigurePipeline(
      WebGPUShader::WebGPUTranslation* vertex_shader,
      WebGPUShader::WebGPUTranslation* pixel_shader,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      xenos::reg::RB_DEPTHCONTROL normalized_depth_control, u32 normalized_color_mask,
      const WebGPURenderTargetCache::RenderPassKey& render_pass_key,
      const TextureLayout*& vertex_textures_out, const TextureLayout*& pixel_textures_out);

  u32 GetPipelineCount() const { return static_cast<u32>(pipelines_.size()); }
  /** Whether the last ConfigurePipeline returned null because the pipeline is still compiling. */
  bool IsLastPipelinePending() const { return last_pipeline_pending_; }
  u32 GetPendingPipelineCount() const { return pipelines_pending_; }

 private:
  /** Render pipeline state; compared and hashed as bytes, so always zeroed first. */
  struct PipelineKey {
    const void* vertex_translation;
    const void* pixel_translation;
    u32 depth_and_color_used;
    u32 sample_count;
    wgpu::TextureFormat depth_format;
    wgpu::TextureFormat color_formats[xenos::kMaxColorRenderTargets];
    wgpu::PrimitiveTopology topology;
    wgpu::IndexFormat strip_index_format;
    wgpu::CullMode cull_mode;
    wgpu::FrontFace front_face;
    u32 unclipped_depth;
    u32 depth_write;
    wgpu::CompareFunction depth_compare;
    u32 stencil_enable;
    wgpu::StencilFaceState stencil_front;
    wgpu::StencilFaceState stencil_back;
    u32 stencil_read_mask;
    u32 stencil_write_mask;
    i32 depth_bias;
    f32 depth_bias_slope_scale;
    struct Target {
      u32 blend_enable;
      wgpu::BlendComponent color;
      wgpu::BlendComponent alpha;
      u32 write_mask;
    } targets[xenos::kMaxColorRenderTargets];
    u32 padding;
    /** Specialization of each fetch constant the shaders sample (TextureStateValue), else 0. */
    u32 texture_states[32];
  };

  /** Writes the active texture state of each fetch constant a shader samples into states. */
  void GetTextureStates(const WebGPUShader* shader, u32* states) const;
  /** Pipeline constants for a shader's texture states; names keeps their key strings. */
  static void MakeTextureStateConstants(const WebGPUShader* shader, const u32* states,
                                        std::vector<std::string>& names,
                                        std::vector<wgpu::ConstantEntry>& entries);

  const TextureLayout* GetTextureLayout(const WebGPUShader* shader, bool is_pixel);
  wgpu::PipelineLayout GetPipelineLayout(const TextureLayout* vertex_textures,
                                         const TextureLayout* pixel_textures, bool pixel_memexport);
  struct AsyncPipeline;
  /** With async set, starts a background creation that completes into it and returns null. */
  wgpu::RenderPipeline CreatePipeline(const PipelineKey& key,
                                      WebGPUShader::WebGPUTranslation* vertex_shader,
                                      WebGPUShader::WebGPUTranslation* pixel_shader,
                                      const wgpu::PipelineLayout& layout,
                                      const std::shared_ptr<AsyncPipeline>& async);
  bool CreateBindingResources();

  wgpu::BindGroupLayout shared_memory_layout_;
  wgpu::BindGroupLayout constants_layout_;
  wgpu::BindGroupLayout shared_memory_memexport_layout_;
  wgpu::BindGroupLayout shared_memory_compute_layout_;
  wgpu::ShaderModule empty_fragment_shader_;
  wgpu::Texture placeholder_texture_2d_array_;
  wgpu::Texture placeholder_texture_3d_;
  wgpu::Texture placeholder_texture_cube_;
  wgpu::TextureView placeholder_view_2d_array_;
  wgpu::TextureView placeholder_view_3d_;
  wgpu::TextureView placeholder_view_cube_;
  wgpu::Sampler placeholder_sampler_;
  /** Key: stage, sampler count, then the dimension of each texture binding. */
  std::map<std::vector<u32>, std::unique_ptr<TextureLayout>> texture_layouts_;
  std::map<std::tuple<const TextureLayout*, const TextureLayout*, bool>, wgpu::PipelineLayout>
      pipeline_layouts_;
  /** Key: the vertex translation and its texture states. */
  std::map<std::pair<const void*, std::vector<u32>>,
           std::pair<wgpu::ComputePipeline, const TextureLayout*>>
      compute_pipelines_;
  struct PipelineKeyHasher {
    size_t operator()(const PipelineKey& key) const;
  };
  struct PipelineKeyEqual {
    bool operator()(const PipelineKey& a, const PipelineKey& b) const;
  };
  /** Result of a background pipeline creation, shared with its callback. */
  struct AsyncPipeline {
    bool done = false;
    wgpu::RenderPipeline pipeline;
    std::string error;
  };
  struct Pipeline {
    wgpu::RenderPipeline pipeline;
    const TextureLayout* vertex_textures;
    const TextureLayout* pixel_textures;
    /** Set while the pipeline is being created in the background. */
    std::shared_ptr<AsyncPipeline> async;
    u64 vertex_hash = 0;
    u64 pixel_hash = 0;
  };
  std::unordered_map<PipelineKey, Pipeline, PipelineKeyHasher, PipelineKeyEqual> pipelines_;
  u32 pipelines_failed_ = 0;
  u32 pipelines_pending_ = 0;
  bool last_pipeline_pending_ = false;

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
