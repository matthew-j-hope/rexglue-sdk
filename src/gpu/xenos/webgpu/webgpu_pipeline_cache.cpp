/**
 * @file        gpu/xenos/webgpu/webgpu_pipeline_cache.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_pipeline_cache.h"

#include <algorithm>

#include <SPIRV/spirv.hpp>

#include <rex/logging/log_category.h>
#include <rex/math.h>

#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/shared_memory.h"
#include "gpu/xenos/webgpu/webgpu_command_processor.h"
#include "gpu/xenos/xenos_settings.h"

namespace rex::gpu::webgpu {

WebGPUPipelineCache::WebGPUPipelineCache(WebGPUCommandProcessor& command_processor,
                                         const xenos::RegisterFile& register_file)
    : command_processor_(command_processor), register_file_(register_file) {}

WebGPUPipelineCache::~WebGPUPipelineCache() {
  Shutdown();
}

bool WebGPUPipelineCache::Initialize() {
  const WebGPUProvider& provider = command_processor_.GetProvider();
  const wgpu::Device& device = provider.GetDevice();
  clip_distance_supported_ = device.HasFeature(wgpu::FeatureName::ClipDistances);

  // What WebGPU guarantees, plus the optional features the device has. Tint reads SPIR-V 1.0
  // (BufferBlock storage) without the float-controls, interlock or demote extensions.
  SPIRVShaderTranslator::Features features(false);
  features.spirv_version = spv::Spv_1_0;
  features.max_storage_buffer_range = static_cast<u32>(std::min<u64>(
      provider.GetLimits().maxStorageBufferBindingSize, u64(SharedMemory::kBufferSize)));
  features.full_draw_index_uint32 = true;
  features.clip_distance = clip_distance_supported_;
  features.tint_restrictions = true;
  shader_translator_ = std::make_unique<SPIRVShaderTranslator>(
      features, /*native_2x_msaa_with_attachments=*/false,
      /*native_2x_msaa_no_attachments=*/false, /*edram_fragment_shader_interlock=*/false);
  return true;
}

void WebGPUPipelineCache::Shutdown() {
  if (modules_created_ || modules_rejected_) {
    REXGPU_INFO("WebGPU: {} shader modules created, {} rejected", modules_created_,
                modules_rejected_);
    modules_created_ = 0;
    modules_rejected_ = 0;
  }
  shaders_.clear();
  shader_translator_.reset();
}

WebGPUShader* WebGPUPipelineCache::LoadShader(xenos::ShaderType shader_type,
                                              const u32* host_address, u32 dword_count,
                                              u64 data_hash) {
  auto [it, inserted] = shaders_.try_emplace(data_hash);
  if (inserted) {
    it->second = std::make_unique<WebGPUShader>(shader_type, data_hash, host_address, dword_count);
  }
  return it->second.get();
}

void WebGPUPipelineCache::AnalyzeShaderUcode(Shader& shader) {
  if (!shader.IsUcodeAnalyzed()) {
    shader.AnalyzeUcode(ucode_disasm_buffer_,
                        command_processor_.GetXenosSettings().dump_shaders.Get());
  }
}

SPIRVShaderTranslator::Modification WebGPUPipelineCache::GetCurrentVertexShaderModification(
    const Shader& shader, Shader::HostVertexShaderType host_vertex_shader_type,
    u32 interpolator_mask, bool ps_param_gen_used) const {
  const auto& regs = register_file_;
  SPIRVShaderTranslator::Modification modification(
      shader_translator_->GetDefaultVertexShaderModification(
          shader.GetDynamicAddressableRegisterCount(
              regs.Get<xenos::reg::SQ_PROGRAM_CNTL>().vs_num_reg),
          host_vertex_shader_type));
  modification.vertex.interpolator_mask = interpolator_mask;
  modification.vertex.tessellation_mode =
      Shader::IsHostVertexShaderTypeDomain(host_vertex_shader_type)
          ? static_cast<u32>(regs.Get<xenos::reg::VGT_HOS_CNTL>().tess_mode)
          : 0;

  // WebGPU has clip distances (optional feature) but no cull distances.
  auto pa_cl_clip_cntl = regs.Get<xenos::reg::PA_CL_CLIP_CNTL>();
  u32 user_clip_planes = pa_cl_clip_cntl.clip_disable ? 0 : pa_cl_clip_cntl.ucp_ena;
  if (!clip_distance_supported_) {
    user_clip_planes = 0;
  }
  modification.vertex.user_clip_plane_cull = 0;
  modification.vertex.user_clip_plane_count = rex::BitCount(user_clip_planes);
  modification.vertex.point_ps_ucp_mode = pa_cl_clip_cntl.ps_ucp_mode;

  if (host_vertex_shader_type == Shader::HostVertexShaderType::kPointListAsTriangleStrip) {
    modification.vertex.output_point_parameters = static_cast<u32>(ps_param_gen_used);
  } else {
    modification.vertex.output_point_parameters = static_cast<u32>(
        (shader.GetWritesPointSizeEdgeFlagKillVertex() & 0b001) &&
        regs.Get<xenos::reg::VGT_DRAW_INITIATOR>().prim_type == xenos::PrimitiveType::kPointList);
  }
  modification.vertex.vertex_kill_and = 0;
  return modification;
}

SPIRVShaderTranslator::Modification WebGPUPipelineCache::GetCurrentPixelShaderModification(
    const Shader& shader, u32 interpolator_mask, u32 param_gen_pos,
    xenos::reg::RB_DEPTHCONTROL normalized_depth_control, bool depth_float24_in_shader,
    bool depth_float24_rounded) const {
  const auto& regs = register_file_;
  SPIRVShaderTranslator::Modification modification(
      shader_translator_->GetDefaultPixelShaderModification(
          shader.GetDynamicAddressableRegisterCount(
              regs.Get<xenos::reg::SQ_PROGRAM_CNTL>().ps_num_reg)));
  modification.pixel.interpolator_mask = interpolator_mask;
  modification.pixel.interpolators_centroid =
      interpolator_mask & ~xenos::GetInterpolatorSamplingPattern(
                              regs.Get<xenos::reg::RB_SURFACE_INFO>().msaa_samples,
                              regs.Get<xenos::reg::SQ_CONTEXT_MISC>().sc_sample_cntl,
                              regs.Get<xenos::reg::SQ_INTERPOLATOR_CNTL>().sampling_pattern);
  if (param_gen_pos < xenos::kMaxInterpolators) {
    modification.pixel.param_gen_enable = 1;
    modification.pixel.param_gen_interpolator = param_gen_pos;
    modification.pixel.param_gen_point = static_cast<u32>(
        regs.Get<xenos::reg::VGT_DRAW_INITIATOR>().prim_type == xenos::PrimitiveType::kPointList);
  } else {
    modification.pixel.param_gen_enable = 0;
    modification.pixel.param_gen_interpolator = 0;
    modification.pixel.param_gen_point = 0;
  }

  // Host render targets, as VulkanPipelineCache: shader-written float24 depth is remapped to the
  // host 0...0.5 range too.
  using DepthStencilMode = SPIRVShaderTranslator::Modification::DepthStencilMode;
  if ((depth_float24_in_shader || shader.IsDepthWritten()) && normalized_depth_control.z_enable &&
      regs.Get<xenos::reg::RB_DEPTH_INFO>().depth_format ==
          xenos::DepthRenderTargetFormat::kD24FS8) {
    modification.pixel.depth_stencil_mode = depth_float24_rounded
                                                ? DepthStencilMode::kFloat24Rounding
                                                : DepthStencilMode::kFloat24Truncating;
  } else {
    // No kEarlyHint: WGSL has no early fragment tests attribute; WebGPU implementations test
    // early on their own when the shader allows it.
    modification.pixel.depth_stencil_mode = DepthStencilMode::kNoModifiers;
  }
  return modification;
}

bool WebGPUPipelineCache::TranslateShaders(WebGPUShader::WebGPUTranslation* vertex_shader,
                                           WebGPUShader::WebGPUTranslation* pixel_shader) {
  if (!vertex_shader->IsTranslated() && !TranslateAnalyzedShader(*vertex_shader)) {
    return false;
  }
  if (!vertex_shader->IsValid() || !vertex_shader->GetShaderModule()) {
    return false;
  }
  if (pixel_shader) {
    if (!pixel_shader->IsTranslated() && !TranslateAnalyzedShader(*pixel_shader)) {
      return false;
    }
    if (!pixel_shader->IsValid() || !pixel_shader->GetShaderModule()) {
      return false;
    }
  }
  return true;
}

bool WebGPUPipelineCache::TranslateAnalyzedShader(WebGPUShader::WebGPUTranslation& translation) {
  Shader& shader = translation.GetShader();
  if (!shader_translator_->TranslateAnalyzedShader(translation)) {
    REXGPU_WARN("WebGPU: shader {:016X} translation failed", shader.GetUcodeDataHash());
    return false;
  }
  if (const std::string dump_path = command_processor_.GetXenosSettings().dump_shaders.Get();
      !dump_path.empty()) {
    translation.DumpTranslation(dump_path, "webgpu");
  }
  if (!translation.GetOrCreateShaderModule(command_processor_.GetProvider())) {
    ++modules_rejected_;
    return false;
  }
  ++modules_created_;
  return true;
}

}  // namespace rex::gpu::webgpu
