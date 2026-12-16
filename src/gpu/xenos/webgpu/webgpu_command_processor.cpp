/**
 * @file        gpu/xenos/webgpu/webgpu_command_processor.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_command_processor.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>

#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>
#if REX_PLATFORM_EMSCRIPTEN
#include <malloc.h>
#include <unistd.h>
#endif

#include <rex/platform.h>
#if REX_PLATFORM_EMSCRIPTEN
#include <emscripten/emscripten.h>
#endif

#include <rex/bit.h>
#include <rex/logging/log_category.h>
#include <rex/math.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/texture.h>

#include "gpu/xenos/host/present_policy.h"
#include "gpu/xenos/host/webgpu/webgpu_presenter.h"
#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/host/webgpu/webgpu_settings.h"
#include "gpu/xenos/host/webgpu/webgpu_upload_buffer_pool.h"
#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/physical_memory.h"
#include "gpu/xenos/pipeline/shader/spirv_system_constants.h"
#include "gpu/xenos/webgpu/webgpu_pipeline_cache.h"
#include "gpu/xenos/webgpu/webgpu_primitive_processor.h"
#include "gpu/xenos/webgpu/webgpu_render_target_cache.h"
#include "gpu/xenos/webgpu/webgpu_shared_memory.h"
#include "gpu/xenos/webgpu/webgpu_texture_cache.h"
#include "gpu/xenos/xenos_graphics_driver_base.h"

namespace rex::gpu::webgpu {

WebGPUCommandProcessor::WebGPUCommandProcessor(XenosGraphicsDriverBase* graphics_system,
                                               const TitleInfo& info, IPhysicalMemory& memory,
                                               IPhysicalWriteWatch& watch,
                                               IGuestInterrupts& interrupts)
    : CommandProcessor(graphics_system, info, memory, watch, interrupts) {}

WebGPUCommandProcessor::~WebGPUCommandProcessor() = default;

void WebGPUCommandProcessor::WriteRegister(u32 index, u32 value) {
  CommandProcessor::WriteRegister(index, value);
  // Texture bindings are only re-evaluated for fetch constants marked as written.
  if (texture_cache_ && index >= std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0) &&
      index <= std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_31_5)) {
    texture_cache_->TextureFetchConstantWritten(
        (index - std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0)) / 6);
  }
}

bool WebGPUCommandProcessor::SetupContext() {
  provider_ = static_cast<const WebGPUProvider*>(graphics_system_->GetProvider());
  if (!provider_) {
    REXGPU_ERROR("WebGPU: no provider for the command processor");
    return false;
  }
  // In the browser the device is made here, on the thread that uses it.
  if (!const_cast<WebGPUProvider*>(provider_)->InitializeDevice()) {
    REXGPU_ERROR("WebGPU: failed to create the device");
    return false;
  }
  upload_buffer_pool_ = std::make_unique<WebGPUUploadBufferPool>(*provider_);
  ProfileScope::profile_enabled_ = provider_->GetSettings().profile.Get();
  shared_memory_ = std::make_unique<WebGPUSharedMemory>(*this, physical_memory_, write_watch_);
  if (!shared_memory_->Initialize()) {
    REXGPU_ERROR("WebGPU: failed to initialize the shared memory");
    return false;
  }
  primitive_processor_ = std::make_unique<WebGPUPrimitiveProcessor>(
      *register_file_, GetXenosSettings(), physical_memory_, write_watch_, *shared_memory_, *this);
  if (!primitive_processor_->Initialize()) {
    REXGPU_ERROR("WebGPU: failed to initialize the primitive processor");
    return false;
  }
  pipeline_cache_ = std::make_unique<WebGPUPipelineCache>(*this, *register_file_);
  if (!pipeline_cache_->Initialize()) {
    REXGPU_ERROR("WebGPU: failed to initialize the pipeline cache");
    return false;
  }
  render_target_cache_ = std::make_unique<WebGPURenderTargetCache>(
      *this, *register_file_, GetXenosSettings(), physical_memory_);
  if (!render_target_cache_->Initialize()) {
    REXGPU_ERROR("WebGPU: failed to initialize the render target cache");
    return false;
  }
  texture_cache_ = std::make_unique<WebGPUTextureCache>(*this, *register_file_,
                                                        GetXenosSettings(), *shared_memory_);
  if (!texture_cache_->Initialize()) {
    REXGPU_ERROR("WebGPU: failed to initialize the texture cache");
    return false;
  }
  texture_cache_->BeginSubmission(++texture_submission_index_);
  {
    wgpu::BindGroupEntry entry{};
    entry.binding = 0;
    entry.buffer = shared_memory_->GetBuffer();
    entry.size = SharedMemory::kBufferSize;
    wgpu::BindGroupDescriptor descriptor{};
    descriptor.label = "xe_shared_memory";
    descriptor.layout = pipeline_cache_->GetSharedMemoryLayout();
    descriptor.entryCount = 1;
    descriptor.entries = &entry;
    shared_memory_bind_group_ = provider_->GetDevice().CreateBindGroup(&descriptor);
  }
  std::memset(&system_constants_, 0, sizeof(system_constants_));
  constants_valid_ = false;
  verify_shared_memory_interval_ =
      static_cast<u32>(std::max(0, provider_->GetSettings().verify_shared_memory.Get()));
  shared_memory_->SetRecordUploads(verify_shared_memory_interval_ != 0);
  REXGPU_INFO("WebGPU: shared memory is a {} MB buffer", SharedMemory::kBufferSize >> 20);
  return true;
}

void WebGPUCommandProcessor::ShutdownContext() {
  if (provider_) {
    Submit();
    provider_->WaitForIdle();
  }
  if (draws_ready_ || draws_pipeline_failed_) {
    REXGPU_INFO("WebGPU: {} draws, {} without a pipeline", draws_ready_, draws_pipeline_failed_);
  }
  pending_memexport_readbacks_.clear();
  free_memexport_readback_buffers_.clear();
  last_resolve_texture_ = nullptr;
  swap_pipelines_.clear();
  fxaa_pipelines_.clear();
  fxaa_shader_ = nullptr;
  fxaa_sampler_ = nullptr;
  fxaa_source_texture_ = nullptr;
  swap_shader_ = nullptr;
  render_pass_pipeline_ = nullptr;
  shared_memory_bind_group_ = nullptr;
  shared_memory_compute_bind_group_ = nullptr;
  shared_memory_memexport_bind_group_ = nullptr;
  memexport_buffer_ = nullptr;
  constant_pages_.clear();
  texture_bind_groups_.clear();
  texture_cache_.reset();
  render_target_cache_.reset();
  pipeline_cache_.reset();
  primitive_processor_.reset();
  shared_memory_.reset();
  command_encoder_ = nullptr;
  upload_buffer_pool_.reset();
  provider_ = nullptr;
}

void WebGPUCommandProcessor::ClearCaches() {
  CommandProcessor::ClearCaches();
  if (shared_memory_) {
    shared_memory_->ClearCache();
  }
}

void WebGPUCommandProcessor::InvalidateGPUMemory() {
  if (shared_memory_) {
    shared_memory_->InvalidateAllPages();
  }
}

const wgpu::CommandEncoder& WebGPUCommandProcessor::EnsureCommandEncoder() {
  if (!command_encoder_) {
    command_encoder_ = provider_->GetDevice().CreateCommandEncoder();
  }
  return command_encoder_;
}

const wgpu::CommandEncoder& WebGPUCommandProcessor::GetCommandEncoder() {
  EndRenderPass();
  return EnsureCommandEncoder();
}

void WebGPUCommandProcessor::EndRenderPass() {
  if (!render_pass_) {
    return;
  }
  render_pass_.End();
  render_pass_ = nullptr;
  render_pass_targets_.fill(nullptr);
  render_pass_pipeline_ = nullptr;
}

bool WebGPUCommandProcessor::EnsureRenderPass() {
  const auto& render_targets = render_target_cache_->GetLastUpdateRenderTargets();
  std::array<const void*, 1 + xenos::kMaxColorRenderTargets> targets;
  bool any = false;
  for (size_t i = 0; i < targets.size(); ++i) {
    targets[i] = render_targets[i];
    any |= render_targets[i] != nullptr;
  }
  if (!any) {
    return false;
  }
  if (render_pass_ && targets == render_pass_targets_) {
    return true;
  }
  EndRenderPass();
  wgpu::RenderPassColorAttachment color_attachments[xenos::kMaxColorRenderTargets] = {};
  u32 color_attachment_count = 0;
  for (u32 i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    color_attachments[i].depthSlice = wgpu::kDepthSliceUndefined;
    if (!render_targets[1 + i]) {
      continue;
    }
    color_attachments[i].view = render_targets[1 + i]->GetView();
    color_attachments[i].loadOp = wgpu::LoadOp::Load;
    color_attachments[i].storeOp = wgpu::StoreOp::Store;
    color_attachment_count = i + 1;
  }
  wgpu::RenderPassDepthStencilAttachment depth_attachment{};
  // Browsers reject a non-finite clear value even when the pass loads depth (the default is NaN).
  depth_attachment.depthClearValue = 0.0f;
  wgpu::RenderPassDescriptor descriptor{};
  descriptor.colorAttachmentCount = color_attachment_count;
  descriptor.colorAttachments = color_attachments;
  if (render_targets[0]) {
    depth_attachment.view = render_targets[0]->GetView();
    depth_attachment.depthLoadOp = wgpu::LoadOp::Load;
    depth_attachment.depthStoreOp = wgpu::StoreOp::Store;
    depth_attachment.stencilLoadOp = wgpu::LoadOp::Load;
    depth_attachment.stencilStoreOp = wgpu::StoreOp::Store;
    descriptor.depthStencilAttachment = &depth_attachment;
  }
  render_pass_ = EnsureCommandEncoder().BeginRenderPass(&descriptor);
  render_pass_targets_ = targets;
  render_pass_.SetBindGroup(SPIRVShaderTranslator::kDescriptorSetSharedMemoryAndEDRAM,
                            shared_memory_bind_group_);
  return true;
}

void WebGPUCommandProcessor::Submit() {
  ProfileScope profile(profile_us_, kProfileSubmit);
  EndRenderPass();
  FlushConstantsBeforeSubmit();
  if (!command_encoder_) {
    return;
  }
  // The staging pages must be unmapped before the copies from them run.
  upload_buffer_pool_->FlushBeforeSubmit();
  if (primitive_processor_) {
    primitive_processor_->FlushBeforeSubmit();
  }
  wgpu::CommandBuffer commands = command_encoder_.Finish();
  command_encoder_ = nullptr;
  provider_->GetQueue().Submit(1, &commands);
  ++submit_count_;
}

void WebGPUCommandProcessor::PrepareForWait() {
  // The guest may wait on work that reads what was uploaded; send it before sleeping. The guest
  // may also read memexport results once the GPU looks idle.
  if (provider_) {
    FlushMemExportReadbacks();
    Submit();
  }
  CommandProcessor::PrepareForWait();
}

Shader* WebGPUCommandProcessor::LoadShader(xenos::ShaderType shader_type, u32,
                                           const u32* host_address, u32 dword_count) {
  const u64 hash = XXH3_64bits(host_address, dword_count * sizeof(u32));
  return pipeline_cache_->LoadShader(shader_type, host_address, dword_count, hash);
}

bool WebGPUCommandProcessor::IssueDraw(xenos::PrimitiveType, u32, IndexBuffer*, bool) {
  ProfileScope profile_draw(profile_us_, kProfileDraw);
  if (!shared_memory_) {
    return true;
  }
  const xenos::RegisterFile& regs = *register_file_;
  if (regs.Get<xenos::reg::RB_MODECONTROL>().edram_mode == xenos::EDRAMMode::kCopy) {
    // A draw in copy mode is a resolve.
    return IssueCopy();
  }

  auto* vertex_shader = static_cast<WebGPUShader*>(GetActiveVertexShader());
  if (!vertex_shader) {
    return false;
  }
  pipeline_cache_->AnalyzeShaderUcode(*vertex_shader);
  const bool memexport_used_vertex = vertex_shader->GetMemExportEMWritten() != 0;
  const xenos::EDRAMMode edram_mode = regs.Get<xenos::reg::RB_MODECONTROL>().edram_mode;
  const bool primitive_polygonal = draw_state::IsPrimitivePolygonal(regs);
  auto* bound_pixel_shader = static_cast<WebGPUShader*>(GetActivePixelShader());
  if (bound_pixel_shader) {
    pipeline_cache_->AnalyzeShaderUcode(*bound_pixel_shader);
  }
  // Vertex memexport runs as a compute shader before the draw (WebGPU has no vertex stores);
  // fragment memexport writes a copy of the shared memory, copied back after the draw.
  const bool memexport_used_bound_pixel = bound_pixel_shader &&
                                          bound_pixel_shader->GetMemExportEMWritten() != 0 &&
                                          edram_mode == xenos::EDRAMMode::kColorDepth;
  bool is_rasterization_done = draw_state::IsRasterizationPotentiallyDone(
      regs, primitive_polygonal, memexport_used_bound_pixel);
  if (regs.Get<xenos::reg::RB_SURFACE_INFO>().surface_pitch == 0 && is_rasterization_done &&
      !memexport_used_vertex) {
    return true;
  }
  WebGPUShader* pixel_shader = nullptr;
  if (is_rasterization_done) {
    if (edram_mode == xenos::EDRAMMode::kColorDepth && bound_pixel_shader &&
        draw_state::IsPixelShaderNeededWithRasterization(*bound_pixel_shader, regs)) {
      pixel_shader = bound_pixel_shader;
    }
  } else if (!memexport_used_vertex) {
    return true;
  }
  const bool memexport_used_pixel = pixel_shader && pixel_shader->GetMemExportEMWritten() != 0;
  if (is_rasterization_done &&
      !draw_state::IsRasterizationDone(regs, primitive_polygonal, memexport_used_pixel)) {
    is_rasterization_done = false;
  }
  if (!is_rasterization_done) {
    pixel_shader = nullptr;
    if (!memexport_used_vertex) {
      return true;
    }
  }
  std::vector<draw_state::MemExportRange> memexport_ranges_vertex, memexport_ranges_pixel;
  if (memexport_used_vertex) {
    draw_state::AddMemExportRanges(regs, *vertex_shader, memexport_ranges_vertex);
  }
  if (pixel_shader && memexport_used_pixel) {
    draw_state::AddMemExportRanges(regs, *pixel_shader, memexport_ranges_pixel);
  }

  const xenos::reg::RB_DEPTHCONTROL normalized_depth_control =
      draw_state::GetNormalizedDepthControl(regs);
  u32 ps_param_gen_pos = UINT32_MAX;
  const u32 interpolator_mask =
      pixel_shader ? (vertex_shader->GetWritesInterpolators() &
                      pixel_shader->GetInterpolatorInputMask(
                          regs.Get<xenos::reg::SQ_PROGRAM_CNTL>(),
                          regs.Get<xenos::reg::SQ_CONTEXT_MISC>(), ps_param_gen_pos))
                   : 0;

  PrimitiveProcessor::ProcessingResult primitive_processing_result;
  if (!primitive_processor_->Process(primitive_processing_result)) {
    REXGPU_WARN("WebGPU: primitive processing failed");
    return false;
  }
  if (!primitive_processing_result.host_draw_vertex_count) {
    return true;
  }
  const Shader::HostVertexShaderType host_vertex_shader_type =
      primitive_processing_result.host_vertex_shader_type;
  if (host_vertex_shader_type != Shader::HostVertexShaderType::kVertex &&
      host_vertex_shader_type != Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
      host_vertex_shader_type != Shader::HostVertexShaderType::kRectangleListAsTriangleStrip) {
    // Tessellation needs tessellation shaders, which WebGPU lacks.
    ++draws_unsupported_;
    return true;
  }
  const SPIRVShaderTranslator::Modification vertex_shader_modification =
      pipeline_cache_->GetCurrentVertexShaderModification(
          *vertex_shader, host_vertex_shader_type, interpolator_mask,
          ps_param_gen_pos != UINT32_MAX);
  const SPIRVShaderTranslator::Modification pixel_shader_modification =
      pixel_shader ? pipeline_cache_->GetCurrentPixelShaderModification(
                         *pixel_shader, interpolator_mask, ps_param_gen_pos,
                         normalized_depth_control, false, false)
                   : SPIRVShaderTranslator::Modification(0);
  auto* vertex_shader_translation = static_cast<WebGPUShader::WebGPUTranslation*>(
      vertex_shader->GetOrCreateTranslation(vertex_shader_modification.value));
  auto* pixel_shader_translation =
      pixel_shader ? static_cast<WebGPUShader::WebGPUTranslation*>(
                         pixel_shader->GetOrCreateTranslation(pixel_shader_modification.value))
                   : nullptr;
  if (!pipeline_cache_->TranslateShaders(vertex_shader_translation, pixel_shader_translation)) {
    if (pipeline_cache_->IsLastShaderPending()) {
      ++draws_shader_pending_;
    } else {
      ++draws_shader_failed_;
    }
    return true;
  }

  WebGPUShader::WebGPUTranslation* vertex_compute_translation = nullptr;
  if (memexport_used_vertex) {
    vertex_compute_translation = static_cast<WebGPUShader::WebGPUTranslation*>(
        vertex_shader->GetOrCreateTranslation(
            pipeline_cache_
                ->GetCurrentVertexShaderModification(
                    *vertex_shader, Shader::HostVertexShaderType::kMemExportCompute, 0, false)
                .value));
    if (!pipeline_cache_->TranslateShaders(vertex_compute_translation, nullptr)) {
      vertex_compute_translation = nullptr;
    }
  }

  if (!RequestVertexBuffers(*vertex_shader)) {
    return false;
  }
  const u32 used_texture_mask =
      vertex_shader->GetUsedTextureMaskAfterTranslation() |
      (pixel_shader ? pixel_shader->GetUsedTextureMaskAfterTranslation() : 0);
  // Texture loads record compute passes and copies, so they come before the render pass.
  {
    ProfileScope profile(profile_us_, kProfileTextures);
    texture_cache_->RequestTextures(used_texture_mask);
  }
  // The CPU data must be in the pages that memexport leaves partly untouched.
  for (const auto* ranges : {&memexport_ranges_vertex, &memexport_ranges_pixel}) {
    for (const draw_state::MemExportRange& range : *ranges) {
      if (!shared_memory_->RequestRange(range.base_address_dwords << 2, range.size_bytes)) {
        REXGPU_WARN("WebGPU: failed to request the memexport range at 0x{:08X}",
                    range.base_address_dwords << 2);
        return false;
      }
    }
  }

  const xenos::reg::RB_DEPTHCONTROL normalized_depth_control_early =
      normalized_depth_control;
  const wgpu::Limits& limits = provider_->GetLimits();
  draw_state::HostViewport viewport_info;
  draw_state::GetHostViewport(GetXenosSettings(), regs, 1, 1, true, limits.maxTextureDimension2D,
                              limits.maxTextureDimension2D, false, normalized_depth_control_early,
                              false, true, pixel_shader && pixel_shader->IsDepthWritten(),
                              viewport_info);
  const u32 normalized_color_mask =
      pixel_shader ? draw_state::GetNormalizedColorMask(regs, pixel_shader->GetWritesColorTargets())
                   : 0;
  SPIRVSystemConstantsInputs constants_inputs{
      .primitive_polygonal = primitive_polygonal,
      .primitive_processing_result = primitive_processing_result,
      .shader_32bit_index_dma = false,
      .compute_memexport_vertex_count = 0,
      .viewport_info = viewport_info,
      .used_texture_mask = used_texture_mask,
      .normalized_depth_control = normalized_depth_control,
      .normalized_color_mask = normalized_color_mask,
      .edram_fragment_shader_interlock = false,
      .host_render_targets = true,
      .draw_resolution_scale_x = 1,
      .draw_resolution_scale_y = 1,
      .gamma_render_target_as_unorm16 = render_target_cache_->IsGammaRenderTargetAsUnorm16(),
      .fixed_rg16_truncated_to_minus_1_to_1 = false,
      .fixed_rgba16_truncated_to_minus_1_to_1 = false,
      .texture_cache = texture_cache_.get(),
      // No view component swizzles in WebGPU: the shaders swizzle.
      .write_texture_swizzles = true,
      .default_texture_host_swizzle = xenos::REXGPU_SWIZZLE_RGBA,
  };

  if (memexport_used_vertex) {
    if (vertex_compute_translation && !memexport_ranges_vertex.empty()) {
      IssueVertexMemExport(*vertex_shader, *vertex_compute_translation, constants_inputs,
                           primitive_processing_result.guest_draw_vertex_count,
                           memexport_ranges_vertex);
    } else {
      ++draws_memexport_skipped_;
    }
  }
  if (!is_rasterization_done) {
    return true;
  }

  // Everything recorded outside the render pass (uploads) is done; the pass opens below.
  bool render_targets_updated;
  {
    ProfileScope profile(profile_us_, kProfileRenderTargets);
    render_targets_updated = render_target_cache_->Update(
        is_rasterization_done, normalized_depth_control, normalized_color_mask, *vertex_shader);
  }
  if (!render_targets_updated) {
    REXGPU_WARN("WebGPU: failed to update the render targets");
    return false;
  }
  if (!render_target_cache_->GetLastUpdateRenderPassKey().depth_and_color_used) {
    ++draws_no_target_;
    if (memexport_used_pixel) {
      ++draws_no_target_memexport_;
    }
    return true;
  }
  const WebGPUPipelineCache::TextureLayout* vertex_textures = nullptr;
  const WebGPUPipelineCache::TextureLayout* pixel_textures = nullptr;
  wgpu::RenderPipeline pipeline = pipeline_cache_->ConfigurePipeline(
      vertex_shader_translation, pixel_shader_translation, primitive_processing_result,
      normalized_depth_control, normalized_color_mask,
      render_target_cache_->GetLastUpdateRenderPassKey(), vertex_textures, pixel_textures);
  if (!pipeline) {
    if (pipeline_cache_->IsLastPipelinePending()) {
      ++draws_pipeline_pending_;
    } else {
      ++draws_pipeline_failed_;
    }
    return true;
  }

  if (!viewport_info.xy_extent[0] || !viewport_info.xy_extent[1]) {
    return true;
  }
  const bool pixel_memexport = pipeline_cache_->IsPixelMemExport(pixel_shader_translation);
  if (pixel_memexport && memexport_ranges_pixel.empty()) {
    // Unknown destinations; the stores would land nowhere that is copied back.
    ++draws_memexport_pixel_skipped_;
    return true;
  }

  // Fragment memexport stores go to a buffer that covers only this draw's ranges, from the
  // lowest one; the shader finds its base in compute_memexport_vertex_count.
  u32 memexport_base_dwords = 0;
  u64 memexport_span_bytes = 0;
  if (pixel_memexport) {
    memexport_base_dwords = UINT32_MAX;
    u64 end_bytes = 0;
    for (const draw_state::MemExportRange& range : memexport_ranges_pixel) {
      memexport_base_dwords = std::min(memexport_base_dwords, range.base_address_dwords);
      end_bytes = std::max(end_bytes, (u64(range.base_address_dwords) << 2) + range.size_bytes);
    }
    memexport_span_bytes = end_bytes - (u64(memexport_base_dwords) << 2);
    constants_inputs.compute_memexport_vertex_count = memexport_base_dwords;
  }
  UpdateSPIRVSystemConstants(regs, constants_inputs, system_constants_);
  wgpu::BindGroup constants_bind_group;
  u32 constants_offsets[SPIRVShaderTranslator::kConstantBufferCount];
  if (!UpdateConstants(*vertex_shader, pixel_shader, constants_bind_group, constants_offsets)) {
    return false;
  }

  // Bind groups first: creating them records nothing, but samplers and views must exist.
  const wgpu::BindGroup vertex_texture_bind_group = GetTextureBindGroup(
      vertex_shader, vertex_textures->layout, vertex_textures->placeholder_bind_group);
  const wgpu::BindGroup pixel_texture_bind_group = GetTextureBindGroup(
      pixel_shader, pixel_textures->layout, pixel_textures->placeholder_bind_group);

  if (pixel_memexport) {
    // Copy the destinations into the memexport buffer, so the bytes the draw does not write
    // survive the copy back; a fresh pass binds it.
    if (!EnsureMemExportBuffer(memexport_span_bytes)) {
      ++draws_memexport_pixel_skipped_;
      return true;
    }
    const wgpu::CommandEncoder& encoder = GetCommandEncoder();
    for (const draw_state::MemExportRange& range : memexport_ranges_pixel) {
      const u64 offset = u64(range.base_address_dwords) << 2;
      encoder.CopyBufferToBuffer(shared_memory_->GetBuffer(), offset, memexport_buffer_,
                                 offset - (u64(memexport_base_dwords) << 2), range.size_bytes);
    }
  }
  if (!EnsureRenderPass()) {
    return true;
  }
  const wgpu::RenderPassEncoder& pass = render_pass_;
  if (pixel_memexport) {
    pass.SetBindGroup(SPIRVShaderTranslator::kDescriptorSetSharedMemoryAndEDRAM,
                      shared_memory_memexport_bind_group_);
  }
  if (render_pass_pipeline_.Get() != pipeline.Get()) {
    pass.SetPipeline(pipeline);
    render_pass_pipeline_ = pipeline;
  }
  pass.SetBindGroup(SPIRVShaderTranslator::kDescriptorSetConstants, constants_bind_group,
                    SPIRVShaderTranslator::kConstantBufferCount, constants_offsets);
  pass.SetBindGroup(SPIRVShaderTranslator::kDescriptorSetTexturesVertex,
                    vertex_texture_bind_group);
  pass.SetBindGroup(SPIRVShaderTranslator::kDescriptorSetTexturesPixel, pixel_texture_bind_group);

  // Attachments share one size; the viewport may extend past it, the scissor may not.
  u32 attachment_width = 0, attachment_height = 0;
  for (const auto* render_target : render_target_cache_->GetLastUpdateRenderTargets()) {
    if (render_target) {
      attachment_width = render_target->GetTexture().GetWidth();
      attachment_height = render_target->GetTexture().GetHeight();
      break;
    }
  }
  pass.SetViewport(static_cast<f32>(viewport_info.xy_offset[0]),
                   static_cast<f32>(viewport_info.xy_offset[1]),
                   static_cast<f32>(viewport_info.xy_extent[0]),
                   static_cast<f32>(viewport_info.xy_extent[1]), viewport_info.z_min,
                   viewport_info.z_max);
  draw_state::Scissor scissor;
  draw_state::GetScissor(regs, scissor);
  const u32 scissor_x = std::min(scissor.offset[0], attachment_width);
  const u32 scissor_y = std::min(scissor.offset[1], attachment_height);
  pass.SetScissorRect(scissor_x, scissor_y,
                      std::min(scissor.extent[0], attachment_width - scissor_x),
                      std::min(scissor.extent[1], attachment_height - scissor_y));
  const wgpu::Color blend_constant = {regs.Get<f32>(xenos::Register::RB_BLEND_RED),
                                      regs.Get<f32>(xenos::Register::RB_BLEND_GREEN),
                                      regs.Get<f32>(xenos::Register::RB_BLEND_BLUE),
                                      regs.Get<f32>(xenos::Register::RB_BLEND_ALPHA)};
  pass.SetBlendConstant(&blend_constant);
  if (normalized_depth_control.stencil_enable) {
    pass.SetStencilReference(regs.Get<xenos::reg::RB_STENCILREFMASK>().stencilref);
  }

  const u32 vertex_count = primitive_processing_result.host_draw_vertex_count;
  if (primitive_processing_result.index_buffer_type ==
      PrimitiveProcessor::ProcessedIndexBufferType::kNone) {
    pass.Draw(vertex_count);
  } else {
    const wgpu::Buffer* index_buffer = nullptr;
    u64 index_offset = 0;
    switch (primitive_processing_result.index_buffer_type) {
      case PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA:
        // Big-endian guest indices; the vertex shader swaps them.
        index_buffer = &shared_memory_->GetBuffer();
        index_offset = primitive_processing_result.guest_index_base;
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted:
        std::tie(index_buffer, index_offset) = primitive_processor_->GetConvertedIndexBuffer(
            primitive_processing_result.host_index_buffer_handle);
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForAuto:
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA:
        std::tie(index_buffer, index_offset) = primitive_processor_->GetBuiltinIndexBuffer(
            primitive_processing_result.host_index_buffer_handle);
        break;
      default:
        return false;
    }
    const bool index_32bit =
        primitive_processing_result.host_index_format == xenos::IndexFormat::kInt32;
    pass.SetIndexBuffer(*index_buffer,
                        index_32bit ? wgpu::IndexFormat::Uint32 : wgpu::IndexFormat::Uint16,
                        index_offset);
    pass.DrawIndexed(vertex_count);
  }
  if (pixel_memexport) {
    // The pass ends here; the next draw opens a new one with the read-only shared memory.
    EndRenderPass();
    const wgpu::CommandEncoder& encoder = EnsureCommandEncoder();
    for (const draw_state::MemExportRange& range : memexport_ranges_pixel) {
      const u64 offset = u64(range.base_address_dwords) << 2;
      encoder.CopyBufferToBuffer(memexport_buffer_, offset - (u64(memexport_base_dwords) << 2),
                                 shared_memory_->GetBuffer(), offset, range.size_bytes);
      shared_memory_->RangeWrittenByGPU(range.base_address_dwords << 2, range.size_bytes);
    }
    ++draws_memexport_pixel_;
    ReadbackMemExport(memexport_ranges_pixel);
  }
  if (render_target_cache_->GetLastUpdateRenderTargets()[1] &&
      provider_->GetSettings().present_render_target.Get() == 2) {
    wgpu::Texture texture = render_target_cache_->GetLastUpdateRenderTargets()[1]->GetTexture();
    auto it = std::find_if(frame_draw_targets_.begin(), frame_draw_targets_.end(),
                           [&](const auto& entry) { return entry.first.Get() == texture.Get(); });
    if (it == frame_draw_targets_.end()) {
      frame_draw_targets_.emplace_back(std::move(texture), 1);
    } else {
      ++it->second;
    }
  }
  ++draws_ready_;
  return true;
}

bool WebGPUCommandProcessor::EnsureMemExportBuffer(u64 size_bytes) {
  // The last dword is never copied back: robust buffer access clamps a store outside the buffer
  // (an address outside the draw's ranges) to the last element.
  const u64 needed = size_bytes + sizeof(u32);
  if (memexport_buffer_ && memexport_buffer_size_ >= needed) {
    return true;
  }
  u64 size = 1u << 20;
  while (size < needed) {
    size <<= 1;
  }
  size = std::min(size, u64(SharedMemory::kBufferSize) + (1u << 20));
  if (size < needed) {
    return false;
  }
  // Draws recorded with the old buffer keep it alive.
  memexport_buffer_ = nullptr;
  shared_memory_memexport_bind_group_ = nullptr;
  memexport_buffer_size_ = 0;
  wgpu::BufferDescriptor descriptor{};
  descriptor.label = "xe_memexport";
  descriptor.size = size;
  descriptor.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc |
                     wgpu::BufferUsage::CopyDst;
  memexport_buffer_ = provider_->GetDevice().CreateBuffer(&descriptor);
  if (!memexport_buffer_) {
    return false;
  }
  wgpu::BindGroupEntry entries[2] = {};
  entries[0].binding = 0;
  entries[0].buffer = shared_memory_->GetBuffer();
  entries[0].size = SharedMemory::kBufferSize;
  entries[1].binding = 1;
  entries[1].buffer = memexport_buffer_;
  entries[1].size = size;
  wgpu::BindGroupDescriptor group_descriptor{};
  group_descriptor.label = "xe_shared_memory_memexport";
  group_descriptor.layout = pipeline_cache_->GetSharedMemoryMemExportLayout();
  group_descriptor.entryCount = 2;
  group_descriptor.entries = entries;
  shared_memory_memexport_bind_group_ = provider_->GetDevice().CreateBindGroup(&group_descriptor);
  if (!shared_memory_memexport_bind_group_) {
    memexport_buffer_ = nullptr;
    return false;
  }
  memexport_buffer_size_ = size;
  REXGPU_INFO("WebGPU: fragment memexport buffer is {} KB", size >> 10);
  return true;
}

void WebGPUCommandProcessor::IssueVertexMemExport(
    const WebGPUShader& vertex_shader, WebGPUShader::WebGPUTranslation& compute_translation,
    SPIRVSystemConstantsInputs constants_inputs, u32 vertex_count,
    const std::vector<draw_state::MemExportRange>& ranges) {
  if (!vertex_count) {
    return;
  }
  const WebGPUPipelineCache::TextureLayout* vertex_textures = nullptr;
  wgpu::ComputePipeline pipeline =
      pipeline_cache_->GetMemExportComputePipeline(&compute_translation, vertex_textures);
  if (!pipeline) {
    ++draws_memexport_skipped_;
    return;
  }
  constants_inputs.compute_memexport_vertex_count = vertex_count;
  UpdateSPIRVSystemConstants(*register_file_, constants_inputs, system_constants_);
  wgpu::BindGroup constants_bind_group;
  u32 constants_offsets[SPIRVShaderTranslator::kConstantBufferCount];
  if (!UpdateConstants(vertex_shader, nullptr, constants_bind_group, constants_offsets)) {
    ++draws_memexport_skipped_;
    return;
  }
  const wgpu::BindGroup texture_bind_group = GetTextureBindGroup(
      &vertex_shader, vertex_textures->layout, vertex_textures->placeholder_bind_group);
  if (!shared_memory_compute_bind_group_) {
    wgpu::BindGroupEntry entry{};
    entry.binding = 0;
    entry.buffer = shared_memory_->GetBuffer();
    entry.size = SharedMemory::kBufferSize;
    wgpu::BindGroupDescriptor descriptor{};
    descriptor.label = "xe_shared_memory_compute";
    descriptor.layout = pipeline_cache_->GetSharedMemoryComputeLayout();
    descriptor.entryCount = 1;
    descriptor.entries = &entry;
    shared_memory_compute_bind_group_ = provider_->GetDevice().CreateBindGroup(&descriptor);
  }
  const wgpu::ComputePassEncoder pass = GetCommandEncoder().BeginComputePass();
  pass.SetPipeline(pipeline);
  pass.SetBindGroup(SPIRVShaderTranslator::kDescriptorSetSharedMemoryAndEDRAM,
                    shared_memory_compute_bind_group_);
  pass.SetBindGroup(SPIRVShaderTranslator::kDescriptorSetConstants, constants_bind_group,
                    SPIRVShaderTranslator::kConstantBufferCount, constants_offsets);
  pass.SetBindGroup(SPIRVShaderTranslator::kDescriptorSetTexturesVertex, texture_bind_group);
  // One invocation per vertex, as the translator lays the vertices out.
  const u32 group_count_x = std::min(vertex_count, SPIRVShaderTranslator::kMemExportComputeDispatchX);
  const u32 group_count_y =
      (vertex_count + SPIRVShaderTranslator::kMemExportComputeDispatchX - 1) /
      SPIRVShaderTranslator::kMemExportComputeDispatchX;
  pass.DispatchWorkgroups(group_count_x, group_count_y, 1);
  pass.End();
  for (const draw_state::MemExportRange& range : ranges) {
    shared_memory_->RangeWrittenByGPU(range.base_address_dwords << 2, range.size_bytes);
  }
  ++draws_memexport_vertex_;
  ReadbackMemExport(ranges);
}

void WebGPUCommandProcessor::ReadbackMemExport(
    const std::vector<draw_state::MemExportRange>& ranges) {
  if (!IsReadbackMemexportEnabled() || ranges.empty()) {
    return;
  }
  ProfileScope profile(profile_us_, kProfileReadback);
  u64 total_size = 0;
  for (const draw_state::MemExportRange& range : ranges) {
    total_size += range.size_bytes;
  }
  if (!total_size) {
    return;
  }
  // Each copy is a multiple of 4 bytes at a 4-byte offset: the ranges are in dwords.
  wgpu::BufferDescriptor descriptor{};
  descriptor.label = "xe_memexport_readback";
  descriptor.size = rex::RoundUpPow2(total_size, u64(4));
  descriptor.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
  wgpu::Buffer readback;
  for (auto it = free_memexport_readback_buffers_.begin();
       it != free_memexport_readback_buffers_.end(); ++it) {
    if (it->GetSize() >= descriptor.size) {
      readback = std::move(*it);
      free_memexport_readback_buffers_.erase(it);
      break;
    }
  }
  if (!readback) {
    const u64 size = descriptor.size;
    descriptor.size = std::max(std::bit_ceil(size), UINT64_C(64) << 10);
    readback = provider_->GetDevice().CreateBuffer(&descriptor);
    descriptor.size = size;
    if (!readback) {
      return;
    }
  }
  EndRenderPass();
  const wgpu::CommandEncoder& encoder = EnsureCommandEncoder();
  u64 offset = 0;
  for (const draw_state::MemExportRange& range : ranges) {
    const u64 size = rex::RoundUpPow2(u64(range.size_bytes), u64(4));
    encoder.CopyBufferToBuffer(shared_memory_->GetBuffer(), u64(range.base_address_dwords) << 2,
                               readback, offset, size);
    offset += size;
  }
  // Submitted now and mapped at once: the map then completes when the GPU gets this far, usually
  // long before the guest syncs, instead of after all the frame's later work.
  Submit();
  auto map_status = std::make_shared<u8>(0);
  wgpu::Future map_future = readback.MapAsync(
      wgpu::MapMode::Read, 0, descriptor.size, wgpu::CallbackMode::WaitAnyOnly,
      [map_status](wgpu::MapAsyncStatus status, wgpu::StringView) {
        *map_status = status == wgpu::MapAsyncStatus::Success ? 1 : 2;
      });
  pending_memexport_readbacks_.push_back({std::move(readback), descriptor.size, ranges,
                                         map_future, std::move(map_status), swap_count_});
  ++memexport_readbacks_;
}

void WebGPUCommandProcessor::FlushMemExportReadbacks(bool wait_all) {
  if (pending_memexport_readbacks_.empty()) {
    return;
  }
  ProfileScope profile(profile_us_, kProfileReadback);
  const bool deferred =
      !wait_all && provider_->GetSettings().memexport_readback_deferred.Get();
  // The maps were requested with the copies; deliver in order (later ones finish after earlier).
  size_t delivered = 0;
  for (; delivered < pending_memexport_readbacks_.size(); ++delivered) {
    PendingMemExportReadback& readback = pending_memexport_readbacks_[delivered];
    if (!*readback.map_status) {
      if (deferred && swap_count_ < readback.swap + 2) {
        // Only a poll; one not done yet waits for a later sync point with all after it.
        provider_->Wait(readback.map_future, 0);
        if (!*readback.map_status) {
          break;
        }
      } else {
        provider_->Wait(readback.map_future);
      }
    }
    if (*readback.map_status != 1) {
      REXGPU_ERROR("WebGPU: failed to map a memexport readback buffer");
      continue;
    }
    const u8* source =
        static_cast<const u8*>(readback.buffer.GetConstMappedRange(0, readback.size));
    for (const draw_state::MemExportRange& range : readback.ranges) {
      if (u8* destination = GetPhysicalForWrite(physical_memory_, range.base_address_dwords << 2,
                                                range.size_bytes)) {
        std::memcpy(destination, source, range.size_bytes);
      }
      source += rex::RoundUpPow2(u64(range.size_bytes), u64(4));
    }
    readback.buffer.Unmap();
    // A few sizes repeat every frame; keep a bounded pool.
    if (free_memexport_readback_buffers_.size() < 32) {
      free_memexport_readback_buffers_.push_back(std::move(readback.buffer));
    }
  }
  pending_memexport_readbacks_.erase(pending_memexport_readbacks_.begin(),
                                     pending_memexport_readbacks_.begin() + delivered);
  ++memexport_readback_flushes_;
}

void WebGPUCommandProcessor::MakeGpuWritesVisible() {
  if (provider_) {
    FlushMemExportReadbacks(false);
  }
}

WebGPUCommandProcessor::ConstantPage* WebGPUCommandProcessor::GetConstantPage(size_t index) {
  static constexpr u32 kBindingSizes[SPIRVShaderTranslator::kConstantBufferCount] = {
      sizeof(SPIRVShaderTranslator::SystemConstants), kFloatConstantsBindingSize,
      kFloatConstantsBindingSize, kBoolLoopConstantsBindingSize, kFetchConstantsBindingSize};
  while (constant_pages_.size() <= index) {
    auto page = std::make_unique<ConstantPage>();
    wgpu::BufferDescriptor descriptor{};
    descriptor.label = "xe_constants";
    // Bindings are as large as the layout says but take only the bytes written in the page
    // (UpdateConstants), so the last one may reach past kConstantPageSize.
    descriptor.size = kConstantPageSize + kFloatConstantsBindingSize;
    descriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
    page->buffer = provider_->GetDevice().CreateBuffer(&descriptor);
    if (!page->buffer) {
      return nullptr;
    }
    wgpu::BindGroupEntry entries[SPIRVShaderTranslator::kConstantBufferCount] = {};
    for (u32 i = 0; i < SPIRVShaderTranslator::kConstantBufferCount; ++i) {
      entries[i].binding = i;
      entries[i].buffer = page->buffer;
      entries[i].size = kBindingSizes[i];
    }
    wgpu::BindGroupDescriptor group_descriptor{};
    group_descriptor.layout = pipeline_cache_->GetConstantsLayout();
    group_descriptor.entryCount = SPIRVShaderTranslator::kConstantBufferCount;
    group_descriptor.entries = entries;
    page->bind_group = provider_->GetDevice().CreateBindGroup(&group_descriptor);
    page->data.resize(kConstantPageSize + kFloatConstantsBindingSize);
    constant_pages_.push_back(std::move(page));
  }
  return constant_pages_[index].get();
}

bool WebGPUCommandProcessor::AllocateTransientUniform(const void* data, u32 size,
                                                      wgpu::Buffer& buffer_out, u32& offset_out) {
  const size_t alignment = provider_->GetLimits().minUniformBufferOffsetAlignment;
  ConstantPage* page = GetConstantPage(constant_page_current_);
  if (!page) {
    return false;
  }
  size_t offset = rex::RoundUpPow2(page->used, alignment);
  if (offset + size > kConstantPageSize) {
    page = GetConstantPage(++constant_page_current_);
    if (!page) {
      return false;
    }
    // The draw constants are in the previous page; the next draw writes them again.
    constants_valid_ = false;
    offset = 0;
  }
  std::memcpy(page->data.data() + offset, data, size);
  page->used = offset + size;
  buffer_out = page->buffer;
  offset_out = static_cast<u32>(offset);
  return true;
}

bool WebGPUCommandProcessor::AllocateStableUniform(const void* data, u32 size,
                                                   wgpu::Buffer& buffer_out, u32& offset_out) {
  const u32 slot_size = std::max(
      UINT32_C(256), u32(provider_->GetLimits().minUniformBufferOffsetAlignment));
  if (!size || size > slot_size) {
    return AllocateTransientUniform(data, size, buffer_out, offset_out);
  }
  StableUniformBuffer* stable = &stable_uniforms_[stable_uniform_current_];
  const u64 hash = XXH3_64bits_withSeed(data, size, size);
  auto [first, last] = stable->slots.equal_range(hash);
  for (auto it = first; it != last; ++it) {
    if (!std::memcmp(stable->data.data() + it->second, data, size)) {
      stable->last_submit = submit_count_;
      buffer_out = stable->buffer;
      offset_out = it->second;
      return true;
    }
  }
  if (stable->buffer && stable->used + slot_size > kStableUniformBufferSize) {
    StableUniformBuffer& other = stable_uniforms_[stable_uniform_current_ ^ 1];
    if (other.buffer && other.last_submit == submit_count_) {
      // Both written for the current submission: nothing may be overwritten yet.
      return AllocateTransientUniform(data, size, buffer_out, offset_out);
    }
    stable_uniform_current_ ^= 1;
    stable = &other;
    stable->slots.clear();
    stable->used = 0;
  }
  if (!stable->buffer) {
    wgpu::BufferDescriptor descriptor{};
    descriptor.label = "xe_stable_uniforms";
    descriptor.size = kStableUniformBufferSize;
    descriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
    stable->buffer = provider_->GetDevice().CreateBuffer(&descriptor);
    if (!stable->buffer) {
      return AllocateTransientUniform(data, size, buffer_out, offset_out);
    }
    stable->data.resize(kStableUniformBufferSize);
  }
  const u32 offset = stable->used;
  stable->used += slot_size;
  std::memcpy(stable->data.data() + offset, data, size);
  provider_->GetQueue().WriteBuffer(stable->buffer, offset, stable->data.data() + offset,
                                    rex::RoundUpPow2(size, UINT32_C(4)));
  stable->slots.emplace(hash, offset);
  stable->last_submit = submit_count_;
  buffer_out = stable->buffer;
  offset_out = offset;
  return true;
}

bool WebGPUCommandProcessor::UpdateConstants(
    const Shader& vertex_shader, const Shader* pixel_shader, wgpu::BindGroup& bind_group_out,
    u32 (&offsets_out)[SPIRVShaderTranslator::kConstantBufferCount]) {
  const xenos::RegisterFile& regs = *register_file_;
  const u32 alignment = provider_->GetLimits().minUniformBufferOffsetAlignment;
  static constexpr u32 kBindingSizes[SPIRVShaderTranslator::kConstantBufferCount] = {
      sizeof(SPIRVShaderTranslator::SystemConstants), kFloatConstantsBindingSize,
      kFloatConstantsBindingSize, kBoolLoopConstantsBindingSize, kFetchConstantsBindingSize};
  static_assert(SPIRVShaderTranslator::kConstantBufferSystem == 0 &&
                SPIRVShaderTranslator::kConstantBufferFloatVertex == 1 &&
                SPIRVShaderTranslator::kConstantBufferFloatPixel == 2 &&
                SPIRVShaderTranslator::kConstantBufferBoolLoop == 3 &&
                SPIRVShaderTranslator::kConstantBufferFetch == 4);

  auto get_page = [this](size_t index) { return GetConstantPage(index); };

  // The contents of each buffer, packed like the Vulkan backend packs them.
  auto build = [&](u32 index, std::vector<u8>& out) {
    switch (index) {
      case SPIRVShaderTranslator::kConstantBufferSystem:
        out.assign(reinterpret_cast<const u8*>(&system_constants_),
                   reinterpret_cast<const u8*>(&system_constants_) + sizeof(system_constants_));
        break;
      case SPIRVShaderTranslator::kConstantBufferFloatVertex:
      case SPIRVShaderTranslator::kConstantBufferFloatPixel: {
        const bool pixel = index == SPIRVShaderTranslator::kConstantBufferFloatPixel;
        out.clear();
        const Shader* shader = pixel ? pixel_shader : &vertex_shader;
        if (!shader) {
          break;
        }
        const Shader::ConstantRegisterMap& map = shader->GetConstantRegisterMap();
        const u32 base = std::to_underlying(pixel ? xenos::Register::SHADER_CONSTANT_256_X
                                                  : xenos::Register::SHADER_CONSTANT_000_X);
        for (u32 i = 0; i < 4; ++i) {
          u64 bits = map.float_bitmap[i];
          u32 constant_index;
          while (rex::bit_scan_forward(bits, &constant_index)) {
            bits &= ~(u64(1) << constant_index);
            const u8* source =
                reinterpret_cast<const u8*>(&regs[base + (i << 8) + (constant_index << 2)]);
            out.insert(out.end(), source, source + sizeof(f32) * 4);
          }
        }
        break;
      }
      case SPIRVShaderTranslator::kConstantBufferBoolLoop: {
        const u8* source = reinterpret_cast<const u8*>(
            &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_BOOL_000_031)]);
        out.assign(source, source + kBoolLoopConstantsBindingSize);
        break;
      }
      case SPIRVShaderTranslator::kConstantBufferFetch: {
        const u8* source = reinterpret_cast<const u8*>(
            &regs[std::to_underlying(xenos::Register::SHADER_CONSTANT_FETCH_00_0)]);
        out.assign(source, source + kFetchConstantsBindingSize);
        break;
      }
    }
  };

  ConstantPage* page = get_page(constant_page_current_);
  if (!page) {
    return false;
  }
  u32 changed = 0;
  for (u32 i = 0; i < SPIRVShaderTranslator::kConstantBufferCount; ++i) {
    build(i, constants_scratch_);
    if (!constants_valid_ || constants_scratch_ != constants_last_[i]) {
      changed |= u32(1) << i;
      constants_last_[i].swap(constants_scratch_);
    }
  }
  if (changed) {
    // Each buffer takes only the bytes it uses: a shader reads just its packed float constants,
    // so the rest of a binding may overlap the next buffers (uniform bindings may overlap). Full
    // 4 KB float blocks made the per-submit WriteBuffer copies the browser's largest GPU cost.
    auto used_size = [&](u32 i) {
      return std::max(std::min(constants_last_[i].size(), size_t(kBindingSizes[i])), size_t(16));
    };
    // A new page holds all buffers, as one bind group covers one buffer.
    size_t needed = 0;
    for (u32 i = 0; i < SPIRVShaderTranslator::kConstantBufferCount; ++i) {
      needed += rex::RoundUpPow2(used_size(i), size_t(alignment));
    }
    if (page->used + needed > kConstantPageSize) {
      page = get_page(++constant_page_current_);
      if (!page) {
        return false;
      }
      changed = (u32(1) << SPIRVShaderTranslator::kConstantBufferCount) - 1;
    }
    for (u32 i = 0; i < SPIRVShaderTranslator::kConstantBufferCount; ++i) {
      if (!(changed & (u32(1) << i))) {
        continue;
      }
      const size_t offset = rex::RoundUpPow2(page->used, size_t(alignment));
      const size_t size = used_size(i);
      std::memset(page->data.data() + offset, 0, size);
      std::memcpy(page->data.data() + offset, constants_last_[i].data(),
                  std::min(constants_last_[i].size(), size));
      constants_offsets_[i] = static_cast<u32>(offset);
      page->used = offset + size;
    }
    constants_valid_ = true;
  }
  bind_group_out = page->bind_group;
  std::memcpy(offsets_out, constants_offsets_, sizeof(constants_offsets_));
  return true;
}

void WebGPUCommandProcessor::FlushConstantsBeforeSubmit() {
  for (size_t i = 0; i <= constant_page_current_ && i < constant_pages_.size(); ++i) {
    ConstantPage& page = *constant_pages_[i];
    if (page.used) {
      provider_->GetQueue().WriteBuffer(page.buffer, 0, page.data.data(),
                                        rex::RoundUpPow2(page.used, size_t(4)));
      page.used = 0;
    }
  }
  constant_page_current_ = 0;
  // Offsets from before are overwritten by the next submission.
  constants_valid_ = false;
}

bool WebGPUCommandProcessor::RequestVertexBuffers(const Shader& vertex_shader) {
  // Every draw re-checks its ranges; the check is a bitmap lookup when nothing changed. The
  // Vulkan and D3D12 backends skip it while a fetch constant stays the same within a frame.
  std::pair<u32, u32> ranges[96];
  size_t range_count = 0;
  const Shader::ConstantRegisterMap& constant_map = vertex_shader.GetConstantRegisterMap();
  for (u32 i = 0; i < rex::CountOf(constant_map.vertex_fetch_bitmap); ++i) {
    u32 bits = constant_map.vertex_fetch_bitmap[i];
    u32 j;
    while (rex::bit_scan_forward(bits, &j)) {
      bits &= ~(u32(1) << j);
      const u32 vfetch_index = i * 32 + j;
      const xenos::VertexFetch vfetch = register_file_->GetVertexFetch(vfetch_index);
      if (vfetch.type != xenos::FetchConstantType::kVertex &&
          !(vfetch.type == xenos::FetchConstantType::kInvalidVertex &&
            GetXenosSettings().allow_invalid_fetch_constants.Get())) {
        REXGPU_WARN("WebGPU: vertex fetch constant {} ({:08X} {:08X}) is invalid", vfetch_index,
                    vfetch.dword_0, vfetch.dword_1);
        return false;
      }
      ranges[range_count++] = {vfetch.address << 2, vfetch.size << 2};
    }
  }
  if (!shared_memory_->RequestRanges(ranges, range_count)) {
    REXGPU_WARN("WebGPU: failed to upload the vertex buffers of a draw");
    return false;
  }
  return true;
}

bool WebGPUCommandProcessor::IssueCopy() {
  if (!render_target_cache_) {
    return true;
  }
  ProfileScope profile(profile_us_, kProfileCopy);
  u32 written_address, written_length;
  if (!render_target_cache_->Resolve(*shared_memory_, *texture_cache_, written_address,
                                     written_length)) {
    return false;
  }
  // The color source is remembered for present_render_target.
  const u32 source = register_file_->Get<xenos::reg::RB_COPY_CONTROL>().copy_src_select;
  const u32 dest_base =
      register_file_->Get<u32>(xenos::Register::RB_COPY_DEST_BASE) & 0x1FFFFFFFu;
  if (source < xenos::kMaxColorRenderTargets) {
    const auto* render_target = render_target_cache_->GetLastUpdateRenderTargets()[1 + source];
    if (render_target) {
      frame_resolves_.emplace_back(dest_base, render_target->GetTexture());
    }
  }
  return true;
}

wgpu::BindGroup WebGPUCommandProcessor::GetTextureBindGroup(
    const SPIRVShader* shader, const wgpu::BindGroupLayout& layout,
    const wgpu::BindGroup& placeholder_bind_group) {
  if (!shader) {
    return placeholder_bind_group;
  }
  const auto& textures = shader->GetTextureBindingsAfterTranslation();
  const auto& samplers = shader->GetSamplerBindingsAfterTranslation();
  if (textures.empty() && samplers.empty()) {
    return placeholder_bind_group;
  }
  texture_bind_group_key_.clear();
  texture_bind_group_key_.push_back(reinterpret_cast<uintptr_t>(layout.Get()));
  texture_bind_group_entries_.clear();
  texture_bind_group_entries_.resize(textures.size() + samplers.size());
  u32 binding = 0;
  for (const SPIRVShader::TranslatedTextureBinding& texture : textures) {
    wgpu::TextureView view = texture_cache_->GetActiveBindingView(
        texture.fetch_constant, texture.dimension, static_cast<bool>(texture.is_signed));
    if (!view) {
      view = pipeline_cache_->GetPlaceholderView(texture.dimension);
    }
    texture_bind_group_key_.push_back(reinterpret_cast<uintptr_t>(view.Get()));
    wgpu::BindGroupEntry& entry = texture_bind_group_entries_[binding];
    entry.binding = binding++;
    entry.textureView = std::move(view);
  }
  for (const SPIRVShader::SamplerBinding& sampler_binding : samplers) {
    wgpu::Sampler sampler =
        texture_cache_->UseSampler(texture_cache_->GetSamplerParameters(sampler_binding));
    texture_bind_group_key_.push_back(reinterpret_cast<uintptr_t>(sampler.Get()));
    wgpu::BindGroupEntry& entry = texture_bind_group_entries_[binding];
    entry.binding = binding++;
    entry.sampler = std::move(sampler);
  }
  auto it = texture_bind_groups_.find(texture_bind_group_key_);
  if (it != texture_bind_groups_.end()) {
    return it->second;
  }
  wgpu::BindGroupDescriptor descriptor{};
  descriptor.layout = layout;
  descriptor.entryCount = texture_bind_group_entries_.size();
  descriptor.entries = texture_bind_group_entries_.data();
  wgpu::BindGroup group = provider_->GetDevice().CreateBindGroup(&descriptor);
  texture_bind_groups_.emplace(texture_bind_group_key_, group);
  return group;
}

bool WebGPUCommandProcessor::GetFrontBuffer(FrontBuffer& front_buffer_out) {
  u32 host_swizzle;
  front_buffer_out.view = texture_cache_->RequestSwapTexture(
      front_buffer_out.width, front_buffer_out.height, front_buffer_out.format, host_swizzle);
  // The guest sets up the 256 entry gamma table for 8_8_8_8 output and the PWL ramp for
  // 2_10_10_10, as the Vulkan backend assumes.
  const bool use_pwl =
      front_buffer_out.format == xenos::TextureFormat::k_2_10_10_10 ||
      front_buffer_out.format == xenos::TextureFormat::k_2_10_10_10_AS_16_16_16_16;
  front_buffer_out.constants = {host_swizzle, u32(use_pwl), 0, 0};
  return front_buffer_out.view != nullptr;
}

wgpu::RenderPipeline WebGPUCommandProcessor::GetSwapPipeline(wgpu::TextureFormat format,
                                                             bool luma) {
  wgpu::RenderPipeline& pipeline = swap_pipelines_[{format, luma}];
  if (pipeline) {
    return pipeline;
  }
  // Copies the front buffer texture, applying the swizzle that WebGPU views cannot and the
  // guest's gamma ramp: the 256 entry table (DC_LUT_30_COLOR, 10 bits per channel, blue in the
  // low bits) or the PWL ramp (DC_LUT_PWL_DATA, 128 base and delta pairs per channel).
  static const char kSwapShader[] = R"(
@group(0) @binding(0) var source : texture_2d_array<f32>;
struct Constants {
  swizzle : u32,
  use_pwl : u32,
}
@group(0) @binding(1) var<uniform> constants : Constants;
// 256 table entries, then 128 * 3 PWL entries.
@group(0) @binding(2) var<uniform> ramp : array<vec4u, 160>;

fn ramp_entry(index : u32) -> u32 {
  return ramp[index >> 2u][index & 3u];
}

fn apply_table(value : f32, channel : u32) -> f32 {
  let entry = ramp_entry(u32(saturate(value) * 255.0 + 0.5));
  // Red is in bits 20:29, green in 10:19, blue in 0:9.
  return f32(extractBits(entry, 20u - 10u * channel, 10u)) / 1023.0;
}

fn apply_pwl(value : f32, channel : u32) -> f32 {
  let value_10b = u32(saturate(value) * 1023.0 + 0.5);
  let entry = ramp_entry(256u + (value_10b >> 3u) * 3u + channel);
  let result = f32(entry & 0xFFFFu) + f32((value_10b & 7u) * (entry >> 16u)) * 0.125;
  return saturate(result * (1.0 / 65472.0));
}

@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn swap_color(position : vec4f) -> vec3f {
  let components = textureLoad(source, vec2i(position.xy), 0, 0);
  var result : vec4f;
  for (var i = 0u; i < 4u; i++) {
    let component = (constants.swizzle >> (3u * i)) & 7u;
    if (component < 4u) {
      result[i] = components[component];
    } else {
      // 4 is the constant 0, 5 the constant 1.
      result[i] = select(0.0, 1.0, component == 5u);
    }
  }
  for (var i = 0u; i < 3u; i++) {
    result[i] = select(apply_table(result[i], i), apply_pwl(result[i], i),
                       constants.use_pwl != 0u);
  }
  return result.rgb;
}

@fragment fn fs(@builtin(position) position : vec4f) -> @location(0) vec4f {
  return vec4f(swap_color(position), 1.0);
}

// For FXAA, which reads the luma from alpha.
@fragment fn fs_luma(@builtin(position) position : vec4f) -> @location(0) vec4f {
  let rgb = swap_color(position);
  return vec4f(rgb, dot(rgb, vec3f(0.299, 0.587, 0.114)));
}
)";
  const wgpu::Device& device = provider_->GetDevice();
  if (!swap_shader_) {
    wgpu::ShaderSourceWGSL source{};
    source.code = kSwapShader;
    wgpu::ShaderModuleDescriptor module_descriptor{};
    module_descriptor.nextInChain = &source;
    module_descriptor.label = "xe_swap";
    swap_shader_ = device.CreateShaderModule(&module_descriptor);
  }
  wgpu::ColorTargetState target{};
  target.format = format;
  wgpu::FragmentState fragment{};
  fragment.module = swap_shader_;
  fragment.entryPoint = luma ? "fs_luma" : "fs";
  fragment.targetCount = 1;
  fragment.targets = &target;
  wgpu::RenderPipelineDescriptor descriptor{};
  descriptor.label = "xe_swap";
  descriptor.vertex.module = swap_shader_;
  descriptor.vertex.entryPoint = "vs";
  descriptor.fragment = &fragment;
  pipeline = device.CreateRenderPipeline(&descriptor);
  return pipeline;
}

bool WebGPUCommandProcessor::IsSwapFXAAEnabled() const {
  const SwapPostEffect effect = GetActualSwapPostEffect();
  return effect == SwapPostEffect::kFXAA || effect == SwapPostEffect::kFXAAExtreme;
}

wgpu::RenderPipeline WebGPUCommandProcessor::GetFXAAPipeline(wgpu::TextureFormat format,
                                                             bool extreme) {
  wgpu::RenderPipeline& pipeline = fxaa_pipelines_[{format, extreme}];
  if (pipeline) {
    return pipeline;
  }
  // The Vulkan and D3D12 swap FXAA (FXAA 3.11 console style), as a full-screen draw. The source
  // holds the gamma-corrected color with its luma in alpha.
  static const char kFXAAShader[] = R"(
@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var source_sampler : sampler;

const kLumaWeights = vec3f(0.299, 0.587, 0.114);

@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn fxaa(position : vec4f, edge_threshold : f32, edge_threshold_min : f32,
        span_max : f32) -> vec4f {
  let dir_reduce_mul = 0.125;
  let dir_reduce_min = 1.0 / 128.0;
  let texel = 1.0 / vec2f(textureDimensions(source));
  let uv = position.xy * texel;
  let rgbm = textureSampleLevel(source, source_sampler, uv, 0.0);
  let luma_m = rgbm.a;
  let luma_nw = textureSampleLevel(source, source_sampler, uv + vec2f(-texel.x, -texel.y), 0.0).a;
  let luma_ne = textureSampleLevel(source, source_sampler, uv + vec2f(texel.x, -texel.y), 0.0).a;
  let luma_sw = textureSampleLevel(source, source_sampler, uv + vec2f(-texel.x, texel.y), 0.0).a;
  let luma_se = textureSampleLevel(source, source_sampler, uv + vec2f(texel.x, texel.y), 0.0).a;
  let luma_min = min(luma_m, min(min(luma_nw, luma_ne), min(luma_sw, luma_se)));
  let luma_max = max(luma_m, max(max(luma_nw, luma_ne), max(luma_sw, luma_se)));
  var result = rgbm.rgb;
  if (luma_max - luma_min >= max(edge_threshold_min, luma_max * edge_threshold)) {
    var dir = vec2f(-((luma_nw + luma_ne) - (luma_sw + luma_se)),
                    (luma_nw + luma_sw) - (luma_ne + luma_se));
    let dir_reduce =
        max((luma_nw + luma_ne + luma_sw + luma_se) * (0.25 * dir_reduce_mul), dir_reduce_min);
    let rcp_dir_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
    dir = clamp(dir * rcp_dir_min, vec2f(-span_max), vec2f(span_max)) * texel;
    let rgb_a = 0.5 * (textureSampleLevel(source, source_sampler, uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb +
                       textureSampleLevel(source, source_sampler, uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb);
    let rgb_b = rgb_a * 0.5 +
                0.25 * (textureSampleLevel(source, source_sampler, uv + dir * -0.5, 0.0).rgb +
                        textureSampleLevel(source, source_sampler, uv + dir * 0.5, 0.0).rgb);
    let luma_b = dot(rgb_b, kLumaWeights);
    result = select(rgb_b, rgb_a, luma_b < luma_min || luma_b > luma_max);
  }
  return vec4f(result, 1.0);
}

@fragment fn fs(@builtin(position) position : vec4f) -> @location(0) vec4f {
  return fxaa(position, 0.166, 0.0833, 8.0);
}

@fragment fn fs_extreme(@builtin(position) position : vec4f) -> @location(0) vec4f {
  return fxaa(position, 0.063, 0.0312, 12.0);
}
)";
  const wgpu::Device& device = provider_->GetDevice();
  if (!fxaa_shader_) {
    fxaa_shader_ = provider_->CreateWGSLModule("xe_fxaa", kFXAAShader);
    wgpu::SamplerDescriptor sampler_descriptor{};
    sampler_descriptor.magFilter = wgpu::FilterMode::Linear;
    sampler_descriptor.minFilter = wgpu::FilterMode::Linear;
    fxaa_sampler_ = device.CreateSampler(&sampler_descriptor);
  }
  wgpu::ColorTargetState target{};
  target.format = format;
  wgpu::FragmentState fragment{};
  fragment.module = fxaa_shader_;
  fragment.entryPoint = extreme ? "fs_extreme" : "fs";
  fragment.targetCount = 1;
  fragment.targets = &target;
  wgpu::RenderPipelineDescriptor descriptor{};
  descriptor.label = "xe_fxaa";
  descriptor.vertex.module = fxaa_shader_;
  descriptor.vertex.entryPoint = "vs";
  descriptor.fragment = &fragment;
  pipeline = device.CreateRenderPipeline(&descriptor);
  return pipeline;
}

#if REX_PLATFORM_EMSCRIPTEN
namespace {
// Read by the page: sequence (0 until the first frame), width, height, row pitch in bytes, and the
// wasm address of the RGBA8 pixels. Two pixel buffers alternate so the page reads a whole frame.
struct WebFrame {
  std::atomic<u32> sequence{0};
  std::atomic<u32> width{0};
  std::atomic<u32> height{0};
  std::atomic<u32> pitch{0};
  std::atomic<u32> pixels{0};
};
WebFrame web_frame;
std::vector<u8> web_frame_pixels[2];
}  // namespace
#endif

#if REX_PLATFORM_EMSCRIPTEN
// The canvas belongs to the command processor's worker; emdawnwebgpu finds it by its selector in
// specialHTMLTargets.
EM_JS(int, rex_webgpu_canvas_create, (), {
  if (typeof OffscreenCanvas === "undefined" || typeof postMessage !== "function") {
    return 0;
  }
  var canvas = new OffscreenCanvas(1, 1);
  specialHTMLTargets["#rex-webgpu-screen"] = canvas;
  globalThis.rexWebGPUScreen = canvas;
  return 1;
});
// The bitmap is transferred, not copied; the canvas gets a new drawing buffer for the next frame.
EM_JS(void, rex_webgpu_canvas_post, (unsigned sequence), {
  var bitmap = globalThis.rexWebGPUScreen.transferToImageBitmap();
  postMessage({rexWebGPUFrame : bitmap, sequence : sequence}, [bitmap]);
});
#endif

bool WebGPUCommandProcessor::PresentToWebCanvas(u32 frontbuffer_width, u32 frontbuffer_height) {
#if REX_PLATFORM_EMSCRIPTEN
  if (web_canvas_failed_ || !provider_->GetSettings().web_canvas.Get()) {
    return false;
  }
  FrontBuffer front_buffer;
  if (!GetFrontBuffer(front_buffer)) {
    return true;
  }
  const u32 width = frontbuffer_width ? std::min(frontbuffer_width, front_buffer.width)
                                      : front_buffer.width;
  const u32 height = frontbuffer_height ? std::min(frontbuffer_height, front_buffer.height)
                                        : front_buffer.height;
  if (!width || !height) {
    return true;
  }
  // BGRA8 is what Chrome prefers on desktop; both are valid for a WebGPU canvas.
  constexpr wgpu::TextureFormat kFormat = wgpu::TextureFormat::BGRA8Unorm;
  if (!web_surface_) {
    if (!rex_webgpu_canvas_create()) {
      REXGPU_WARN("WebGPU: no OffscreenCanvas in this worker, frames are read back instead");
      web_canvas_failed_ = true;
      return false;
    }
    wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector source{};
    source.selector = "#rex-webgpu-screen";
    wgpu::SurfaceDescriptor descriptor{};
    descriptor.nextInChain = &source;
    web_surface_ = provider_->GetInstance().CreateSurface(&descriptor);
    if (!web_surface_) {
      REXGPU_WARN("WebGPU: the canvas surface was not created, frames are read back instead");
      web_canvas_failed_ = true;
      return false;
    }
    web_surface_width_ = 0;
  }
  if (web_surface_width_ != width || web_surface_height_ != height) {
    wgpu::SurfaceConfiguration configuration{};
    configuration.device = provider_->GetDevice();
    configuration.format = kFormat;
    configuration.usage = wgpu::TextureUsage::RenderAttachment;
    configuration.alphaMode = wgpu::CompositeAlphaMode::Opaque;
    configuration.width = width;
    configuration.height = height;
    configuration.presentMode = wgpu::PresentMode::Fifo;
    web_surface_.Configure(&configuration);
    web_surface_width_ = width;
    web_surface_height_ = height;
  }
  wgpu::SurfaceTexture surface_texture;
  web_surface_.GetCurrentTexture(&surface_texture);
  if (!surface_texture.texture ||
      (surface_texture.status != wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal &&
       surface_texture.status != wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal)) {
    return true;
  }
  if (!DrawFrontBuffer(front_buffer, surface_texture.texture)) {
    return true;
  }
  Submit();
  rex_webgpu_canvas_post(++web_frame_sequence_);
  return true;
#else
  (void)frontbuffer_width;
  (void)frontbuffer_height;
  return false;
#endif
}

void WebGPUCommandProcessor::ReadBackFrontBuffer(u32 frontbuffer_width, u32 frontbuffer_height) {
#if REX_PLATFORM_EMSCRIPTEN
  FrontBuffer front_buffer;
  if (!GetFrontBuffer(front_buffer)) {
    return;
  }
  const u32 width = frontbuffer_width ? std::min(frontbuffer_width, front_buffer.width)
                                      : front_buffer.width;
  const u32 height = frontbuffer_height ? std::min(frontbuffer_height, front_buffer.height)
                                        : front_buffer.height;
  if (!width || !height) {
    return;
  }
  const wgpu::Device& device = provider_->GetDevice();
  if (!readback_frame_texture_ || readback_frame_texture_.GetWidth() != width ||
      readback_frame_texture_.GetHeight() != height) {
    wgpu::TextureDescriptor descriptor{};
    descriptor.label = "xe_readback_frame";
    descriptor.size = {width, height, 1};
    descriptor.format = wgpu::TextureFormat::RGBA8Unorm;
    descriptor.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
    readback_frame_texture_ = device.CreateTexture(&descriptor);
    readback_frame_buffer_ = nullptr;
  }
  const u32 pitch = rex::RoundUpPow2(width * 4, 256u);
  if (!readback_frame_buffer_) {
    wgpu::BufferDescriptor descriptor{};
    descriptor.label = "xe_readback_frame";
    descriptor.size = u64(pitch) * height;
    descriptor.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
    readback_frame_buffer_ = device.CreateBuffer(&descriptor);
  }
  if (!DrawFrontBuffer(front_buffer, readback_frame_texture_)) {
    return;
  }
  wgpu::TexelCopyTextureInfo source{};
  source.texture = readback_frame_texture_;
  wgpu::TexelCopyBufferInfo destination{};
  destination.buffer = readback_frame_buffer_;
  destination.layout.bytesPerRow = pitch;
  destination.layout.rowsPerImage = height;
  wgpu::Extent3D size{width, height, 1};
  EnsureCommandEncoder().CopyTextureToBuffer(&source, &destination, &size);
  Submit();
  bool mapped = false;
  const u64 buffer_size = u64(pitch) * height;
  provider_->Wait(readback_frame_buffer_.MapAsync(
      wgpu::MapMode::Read, 0, buffer_size, wgpu::CallbackMode::WaitAnyOnly,
      [&mapped](wgpu::MapAsyncStatus status, wgpu::StringView) {
        mapped = status == wgpu::MapAsyncStatus::Success;
      }));
  if (!mapped) {
    return;
  }
  const u32 sequence = web_frame.sequence.load() + 1;
  std::vector<u8>& pixels = web_frame_pixels[sequence & 1];
  pixels.resize(buffer_size);
  std::memcpy(pixels.data(), readback_frame_buffer_.GetConstMappedRange(0, buffer_size),
              buffer_size);
  readback_frame_buffer_.Unmap();
  web_frame.width.store(width);
  web_frame.height.store(height);
  web_frame.pitch.store(pitch);
  web_frame.pixels.store(static_cast<u32>(reinterpret_cast<uintptr_t>(pixels.data())));
  web_frame.sequence.store(sequence);
#else
  (void)frontbuffer_width;
  (void)frontbuffer_height;
#endif
}

bool WebGPUCommandProcessor::DrawFrontBuffer(const FrontBuffer& front_buffer,
                                             const wgpu::Texture& output) {
  const bool fxaa = IsSwapFXAAEnabled();
  // With FXAA the gamma ramp goes into a float texture the size of the output, luma in alpha.
  wgpu::Texture swap_target = output;
  if (fxaa) {
    if (!fxaa_source_texture_ || fxaa_source_texture_.GetWidth() != output.GetWidth() ||
        fxaa_source_texture_.GetHeight() != output.GetHeight()) {
      wgpu::TextureDescriptor descriptor{};
      descriptor.label = "xe_fxaa_source";
      descriptor.size = {output.GetWidth(), output.GetHeight(), 1};
      descriptor.format = wgpu::TextureFormat::RGBA16Float;
      descriptor.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
      fxaa_source_texture_ = provider_->GetDevice().CreateTexture(&descriptor);
    }
    swap_target = fxaa_source_texture_;
  }
  wgpu::RenderPipeline pipeline = GetSwapPipeline(swap_target.GetFormat(), fxaa);
  wgpu::Buffer constants_buffer;
  u32 constants_offset;
  // The gamma ramp registers, as written by the guest.
  std::array<u32, 256 + 128 * 3> ramp;
  static_assert(sizeof(xenos::reg::DC_LUT_30_COLOR) * 256 + sizeof(xenos::reg::DC_LUT_PWL_DATA) * 128 * 3 ==
                sizeof(ramp));
  std::memcpy(ramp.data(), GetGammaRamp256EntryTable(), sizeof(u32) * 256);
  std::memcpy(ramp.data() + 256, GetGammaRampPWLRGB(), sizeof(u32) * 128 * 3);
  wgpu::Buffer ramp_buffer;
  u32 ramp_offset;
  if (!pipeline ||
      !AllocateTransientUniform(front_buffer.constants.data(),
                                sizeof(front_buffer.constants), constants_buffer,
                                constants_offset) ||
      !AllocateTransientUniform(ramp.data(), sizeof(ramp), ramp_buffer, ramp_offset)) {
    return false;
  }
  wgpu::BindGroupEntry entries[3] = {};
  entries[0].binding = 0;
  entries[0].textureView = front_buffer.view;
  entries[1].binding = 1;
  entries[1].buffer = constants_buffer;
  entries[1].offset = constants_offset;
  entries[1].size = sizeof(front_buffer.constants);
  entries[2].binding = 2;
  entries[2].buffer = ramp_buffer;
  entries[2].offset = ramp_offset;
  entries[2].size = sizeof(ramp);
  wgpu::BindGroupDescriptor group_descriptor{};
  group_descriptor.layout = pipeline.GetBindGroupLayout(0);
  group_descriptor.entryCount = 3;
  group_descriptor.entries = entries;
  wgpu::BindGroup group = provider_->GetDevice().CreateBindGroup(&group_descriptor);
  auto draw = [this](const wgpu::Texture& target, const wgpu::RenderPipeline& draw_pipeline,
                     const wgpu::BindGroup& draw_group) {
    wgpu::RenderPassColorAttachment attachment{};
    attachment.view = target.CreateView();
    attachment.depthSlice = wgpu::kDepthSliceUndefined;
    attachment.loadOp = wgpu::LoadOp::Clear;
    attachment.storeOp = wgpu::StoreOp::Store;
    wgpu::RenderPassDescriptor pass_descriptor{};
    pass_descriptor.colorAttachmentCount = 1;
    pass_descriptor.colorAttachments = &attachment;
    wgpu::RenderPassEncoder pass = GetCommandEncoder().BeginRenderPass(&pass_descriptor);
    pass.SetPipeline(draw_pipeline);
    pass.SetBindGroup(0, draw_group);
    pass.Draw(3);
    pass.End();
  };
  draw(swap_target, pipeline, group);
  if (fxaa) {
    const wgpu::RenderPipeline fxaa_pipeline = GetFXAAPipeline(
        output.GetFormat(), GetActualSwapPostEffect() == SwapPostEffect::kFXAAExtreme);
    if (!fxaa_pipeline) {
      return false;
    }
    wgpu::BindGroupEntry fxaa_entries[2] = {};
    fxaa_entries[0].binding = 0;
    fxaa_entries[0].textureView = fxaa_source_texture_.CreateView();
    fxaa_entries[1].binding = 1;
    fxaa_entries[1].sampler = fxaa_sampler_;
    wgpu::BindGroupDescriptor fxaa_group_descriptor{};
    fxaa_group_descriptor.layout = fxaa_pipeline.GetBindGroupLayout(0);
    fxaa_group_descriptor.entryCount = 2;
    fxaa_group_descriptor.entries = fxaa_entries;
    draw(output, fxaa_pipeline,
         provider_->GetDevice().CreateBindGroup(&fxaa_group_descriptor));
  }
  Submit();
  return true;
}

void WebGPUCommandProcessor::IssueSwap(u32 frontbuffer_ptr, u32 frontbuffer_width,
                                       u32 frontbuffer_height) {
  if (!graphics_system_ || !provider_) {
    return;
  }
  FlushMemExportReadbacks(false);
  ProfileScope profile(profile_us_, kProfileSwap);
  Submit();
  primitive_processor_->EndFrame();
  // Dawn keeps objects alive while submitted work uses them, so textures may go at once.
  texture_bind_groups_.clear();
  texture_cache_->CompletedSubmissionUpdated(texture_submission_index_);
  texture_cache_->BeginSubmission(++texture_submission_index_);
  texture_cache_->BeginFrame();
  ++swap_count_;
  if (const i32 lose_at = provider_->GetSettings().test_device_lost_at.Get();
      lose_at > 0 && swap_count_ == u64(lose_at)) {
    REXGPU_WARN("WebGPU: destroying the device at swap {} (gpu.webgpu.test_device_lost_at)",
                swap_count_);
    provider_->GetDevice().Destroy();
  }
  pipeline_cache_->PumpPipelineList();
  if (swap_count_ % 600 == 0) {
    REXGPU_INFO(
        "WebGPU: {} draws, {} with rejected shaders, {} waiting for a converted shader ({} converted, {} failed), {} without a pipeline, {} waiting for one, {} without a target ({} with pixel memexport), "
        "{} unsupported, {} "
        "with memexport skipped, {} pixel skipped; {} vertex and {} pixel memexport, {} read back in {} waits; {} pipelines ({} of {} from the list); {} shaders translated in {} ms; {} clears, {} skipped; {} transfers, {} skipped; {} resolve copies, {} skipped; "
        "{} texture loads, {} failed; last resolve source {}x{} format {} samples {}",
        draws_ready_, draws_shader_failed_, draws_shader_pending_,
        provider_->GetWGSLConvertedCount(), provider_->GetWGSLConvertFailedCount(),
        draws_pipeline_failed_, draws_pipeline_pending_,
        draws_no_target_, draws_no_target_memexport_,
        draws_unsupported_,
        draws_memexport_skipped_, draws_memexport_pixel_skipped_, draws_memexport_vertex_,
        draws_memexport_pixel_, memexport_readbacks_, memexport_readback_flushes_,
        pipeline_cache_->GetPipelineCount(), pipeline_cache_->GetListPipelinesUsed(),
        pipeline_cache_->GetListPipelineCount(), pipeline_cache_->GetTranslationCount(),
        pipeline_cache_->GetTranslationMicroseconds() / 1000,
        render_target_cache_->GetClearCount(), render_target_cache_->GetClearSkippedCount(),
        render_target_cache_->GetTransferCount(), render_target_cache_->GetTransferSkippedCount(),
        render_target_cache_->GetResolveCopyCount(),
        render_target_cache_->GetResolveCopySkippedCount(), texture_cache_->GetLoadCount(),
        texture_cache_->GetLoadFailedCount(),
        last_resolve_texture_ ? last_resolve_texture_.GetWidth() : 0,
        last_resolve_texture_ ? last_resolve_texture_.GetHeight() : 0,
        last_resolve_texture_ ? static_cast<u32>(last_resolve_texture_.GetFormat()) : 0,
        last_resolve_texture_ ? last_resolve_texture_.GetSampleCount() : 0);
    // Draw includes textures, render targets and readbacks of draws; swap includes its submit.
    const auto now = std::chrono::steady_clock::now();
    const u64 wall_us = u64(
        std::chrono::duration_cast<std::chrono::microseconds>(now - profile_start_).count());
    if (!ProfileScope::profile_enabled_) {
      REXGPU_INFO("WebGPU: 600 swaps in {} ms (gpu.webgpu.profile for the sections)",
                  wall_us / 1000);
    } else {
      REXGPU_INFO(
        "WebGPU profile, ms per swap over {} ms: draw {:.2f} (textures {:.2f}, render targets "
        "{:.2f}, readback {:.2f}), copy {:.2f}, submit {:.2f}, swap {:.2f}",
        wall_us / 1000, profile_us_[kProfileDraw] / 600000.0,
        profile_us_[kProfileTextures] / 600000.0, profile_us_[kProfileRenderTargets] / 600000.0,
        profile_us_[kProfileReadback] / 600000.0, profile_us_[kProfileCopy] / 600000.0,
        profile_us_[kProfileSubmit] / 600000.0, profile_us_[kProfileSwap] / 600000.0);
    }
    REXGPU_INFO("WebGPU: bind groups {} from the cache, {} created",
                provider_->GetBindGroupCacheHits(), provider_->GetBindGroupCacheMisses());
#if REX_PLATFORM_EMSCRIPTEN
    {
      // The host heap is what is left of the 4 GB above the guest (GLOBAL_BASE).
      const struct mallinfo info = mallinfo();
      REXGPU_INFO("WebGPU: host heap {} MB in use, {} MB free in the heap, top {} MB",
                  u64(info.uordblks) >> 20, u64(info.fordblks) >> 20,
                  (u64(reinterpret_cast<uintptr_t>(sbrk(0))) - 0xC0000000u) >> 20);
    }
#endif
    profile_us_.fill(0);
    profile_start_ = now;
  }
  if (pipeline_cache_->GetPendingPipelineCount()) {
    // Background pipeline creations report back here too, not only when a draw asks again.
    provider_->GetInstance().ProcessEvents();
  }
  if (verify_shared_memory_interval_ && swap_count_ % verify_shared_memory_interval_ == 0) {
    shared_memory_->VerifyValidPages();
  }
  Presenter* presenter = graphics_system_->GetHostPresenter();
  if (!presenter) {
#if REX_PLATFORM_EMSCRIPTEN
    frame_resolves_.clear();
    if (!PresentToWebCanvas(frontbuffer_width, frontbuffer_height)) {
      ReadBackFrontBuffer(frontbuffer_width, frontbuffer_height);
    }
#endif
    return;
  }
  const i32 present_render_target = provider_->GetSettings().present_render_target.Get();
  if (present_render_target) {
    // The swap's texture fetch constant 0 holds the front buffer, as GetFrontBuffer reads it.
    const u32 front_buffer_base =
        frontbuffer_ptr ? (frontbuffer_ptr & 0x1FFFFFFFu)
                        : (register_file_->GetTextureFetch(0).base_address << 12);
    if (present_render_target == 1) {
      for (const auto& resolve : frame_resolves_) {
        if (resolve.first == front_buffer_base) {
          last_resolve_texture_ = resolve.second;
        }
      }
    } else {
      // The most draws times width, besides the source of the front buffer (a composite).
      const void* front_buffer_source = nullptr;
      for (const auto& resolve : frame_resolves_) {
        if (resolve.first == front_buffer_base) {
          front_buffer_source = resolve.second.Get();
        }
      }
      u64 most_weight = 0;
      u32 most_draws = 0;
      for (const auto& [texture, draws] : frame_draw_targets_) {
        const u64 weight = u64(draws) * texture.GetWidth();
        if (texture.Get() != front_buffer_source && weight > most_weight) {
          most_weight = weight;
          most_draws = draws;
          last_resolve_texture_ = texture;
        }
      }
      if (swap_count_ == 900) {
        for (const auto& [texture, draws] : frame_draw_targets_) {
          REXGPU_INFO("WebGPU: draw target {}x{} format {} samples {}: {} draws: {}",
                      texture.GetWidth(), texture.GetHeight(),
                      static_cast<u32>(texture.GetFormat()), texture.GetSampleCount(), draws,
                      DescribeRenderTarget(texture));
        }
      }
      if (swap_count_ == 300 || swap_count_ == 900) {
        REXGPU_INFO("WebGPU: presenting {}x{} with {} samples, {} draws: {}",
                    last_resolve_texture_.GetWidth(), last_resolve_texture_.GetHeight(),
                    last_resolve_texture_.GetSampleCount(), most_draws,
                    DescribeRenderTarget(last_resolve_texture_));
      }
    }
    frame_draw_targets_.clear();
    frame_resolves_.clear();
    PresentRenderTarget(*presenter, frontbuffer_width, frontbuffer_height);
    return;
  }
  frame_resolves_.clear();
  FrontBuffer front_buffer;
  if (!GetFrontBuffer(front_buffer)) {
    return;
  }
  // The texture may be padded; the swap packet gives the visible size.
  const u32 output_width = frontbuffer_width ? std::min(frontbuffer_width, front_buffer.width)
                                             : front_buffer.width;
  const u32 output_height = frontbuffer_height ? std::min(frontbuffer_height, front_buffer.height)
                                               : front_buffer.height;

  const VideoMode video_mode = title_info_.video_mode;
  u32 display_width = std::max(static_cast<u32>(1), video_mode.width);
  u32 display_height = std::max(static_cast<u32>(1), video_mode.height);
  TryParsePresentAspect(GetXenosSettings().present_aspect.Get(), display_width, display_height);

  presenter->RefreshGuestOutput(
      output_width, output_height, display_width, display_height,
      [this, &front_buffer](Presenter::GuestOutputRefreshContext& context) -> bool {
        auto& webgpu_context =
            static_cast<WebGPUPresenter::WebGPUGuestOutputRefreshContext&>(context);
        // As on Vulkan: the PWL gamma ramp and FXAA give more than 8 bits per channel.
        webgpu_context.SetIs8bpc(!front_buffer.constants[1] && !IsSwapFXAAEnabled());
        return DrawFrontBuffer(front_buffer, webgpu_context.GetTexture());
      });
}

void WebGPUCommandProcessor::PresentRenderTarget(Presenter& presenter, u32 frontbuffer_width,
                                                 u32 frontbuffer_height) {
  if (!last_resolve_texture_) {
    return;
  }
  // Debugging only: read back on the CPU, which converts any format, and upload as RGBA8.
  const u32 width = std::min(frontbuffer_width ? frontbuffer_width : 1280,
                             last_resolve_texture_.GetWidth());
  const u32 height = std::min(frontbuffer_height ? frontbuffer_height : 720,
                              last_resolve_texture_.GetHeight());
  if (!ReadRenderTargetRGBA8(last_resolve_texture_, width, height, present_pixels_)) {
    return;
  }
  const VideoMode video_mode = title_info_.video_mode;
  u32 display_width = std::max(static_cast<u32>(1), video_mode.width);
  u32 display_height = std::max(static_cast<u32>(1), video_mode.height);
  TryParsePresentAspect(GetXenosSettings().present_aspect.Get(), display_width, display_height);
  presenter.RefreshGuestOutput(
      width, height, display_width, display_height,
      [this, width, height](Presenter::GuestOutputRefreshContext& context) -> bool {
        auto& webgpu_context =
            static_cast<WebGPUPresenter::WebGPUGuestOutputRefreshContext&>(context);
        webgpu_context.SetIs8bpc(true);
        wgpu::TexelCopyTextureInfo destination{};
        destination.texture = webgpu_context.GetTexture();
        wgpu::TexelCopyBufferLayout layout{};
        layout.bytesPerRow = width * 4;
        layout.rowsPerImage = height;
        wgpu::Extent3D size = {width, height, 1};
        // The guest output is RGB10A2: widen each 8-bit channel (v * 1023 / 255, rounded).
        for (u32& pixel : present_pixels_) {
          u32 packed = u32(3) << 30;
          for (u32 channel = 0; channel < 3; ++channel) {
            const u32 value = (pixel >> (8 * channel)) & 0xFF;
            packed |= ((value * 1023 + 127) / 255) << (10 * channel);
          }
          pixel = packed;
        }
        provider_->GetQueue().WriteTexture(&destination, present_pixels_.data(),
                                           size_t(width) * height * 4, &layout, &size);
        return true;
      });
}

bool WebGPUCommandProcessor::ReadRenderTargetRGBA8(const wgpu::Texture& source_texture, u32 width,
                                                   u32 height, std::vector<u32>& pixels_out) {
  const wgpu::TextureFormat format = source_texture.GetFormat();
  u32 bytes_per_pixel;
  switch (format) {
    case wgpu::TextureFormat::RGBA8Unorm:
    case wgpu::TextureFormat::RGB10A2Unorm:
      bytes_per_pixel = 4;
      break;
    case wgpu::TextureFormat::RGBA16Float:
      bytes_per_pixel = 8;
      break;
    default:
      return false;
  }
  wgpu::Texture texture = source_texture;
  wgpu::CommandEncoder encoder = provider_->GetDevice().CreateCommandEncoder();
  if (source_texture.GetSampleCount() > 1) {
    wgpu::TextureDescriptor descriptor{};
    descriptor.size = {source_texture.GetWidth(), source_texture.GetHeight(), 1};
    descriptor.format = format;
    descriptor.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
    texture = provider_->GetDevice().CreateTexture(&descriptor);
    wgpu::RenderPassColorAttachment attachment{};
    attachment.view = source_texture.CreateView();
    attachment.resolveTarget = texture.CreateView();
    attachment.depthSlice = wgpu::kDepthSliceUndefined;
    attachment.loadOp = wgpu::LoadOp::Load;
    attachment.storeOp = wgpu::StoreOp::Store;
    wgpu::RenderPassDescriptor pass_descriptor{};
    pass_descriptor.colorAttachmentCount = 1;
    pass_descriptor.colorAttachments = &attachment;
    encoder.BeginRenderPass(&pass_descriptor).End();
  }
  const u32 bytes_per_row = rex::RoundUpPow2(width * bytes_per_pixel, 256u);
  wgpu::BufferDescriptor descriptor{};
  descriptor.size = u64(bytes_per_row) * height;
  descriptor.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
  wgpu::Buffer buffer = provider_->GetDevice().CreateBuffer(&descriptor);
  wgpu::TexelCopyTextureInfo source{};
  source.texture = texture;
  wgpu::TexelCopyBufferInfo destination{};
  destination.buffer = buffer;
  destination.layout.bytesPerRow = bytes_per_row;
  destination.layout.rowsPerImage = height;
  wgpu::Extent3D size = {width, height, 1};
  encoder.CopyTextureToBuffer(&source, &destination, &size);
  wgpu::CommandBuffer commands = encoder.Finish();
  provider_->GetQueue().Submit(1, &commands);
  bool mapped = false;
  provider_->GetInstance().WaitAny(
      buffer.MapAsync(wgpu::MapMode::Read, 0, descriptor.size, wgpu::CallbackMode::WaitAnyOnly,
                      [&mapped](wgpu::MapAsyncStatus status, wgpu::StringView) {
                        mapped = status == wgpu::MapAsyncStatus::Success;
                      }),
      UINT64_MAX);
  if (!mapped) {
    return false;
  }
  const u8* data = static_cast<const u8*>(buffer.GetConstMappedRange());
  pixels_out.resize(size_t(width) * height);
  auto to_8bit = [](f32 value) -> u32 {
    value = std::clamp(value, 0.0f, 1.0f);
    return static_cast<u32>(value * 255.0f + 0.5f);
  };
  for (u32 y = 0; y < height; ++y) {
    const u8* row = data + size_t(y) * bytes_per_row;
    u32* out = pixels_out.data() + size_t(y) * width;
    for (u32 x = 0; x < width; ++x) {
      switch (format) {
        case wgpu::TextureFormat::RGBA8Unorm:
          std::memcpy(&out[x], row + x * 4, 4);
          break;
        case wgpu::TextureFormat::RGB10A2Unorm: {
          u32 value;
          std::memcpy(&value, row + x * 4, 4);
          out[x] = ((value >> 2) & 0xFF) | (((value >> 12) & 0xFF) << 8) |
                   (((value >> 22) & 0xFF) << 16) | (((value >> 30) * 0x55) << 24);
          break;
        }
        default: {
          u16 halves[4];
          std::memcpy(halves, row + x * 8, 8);
          out[x] = to_8bit(xenos::HalfToFloat(halves[0])) |
                   (to_8bit(xenos::HalfToFloat(halves[1])) << 8) |
                   (to_8bit(xenos::HalfToFloat(halves[2])) << 16) |
                   (to_8bit(xenos::HalfToFloat(halves[3])) << 24);
        }
      }
    }
  }
  buffer.Unmap();
  return true;
}

std::string WebGPUCommandProcessor::DescribeRenderTarget(const wgpu::Texture& texture) {
  const u32 width = std::min(texture.GetWidth(), 1280u);
  const u32 height = std::min(texture.GetHeight(), 720u);
  std::vector<u32> pixels;
  if (!ReadRenderTargetRGBA8(texture, width, height, pixels)) {
    return "format not read";
  }
  u64 rgb_nonzero = 0, alpha_nonzero = 0, sum[4] = {};
  for (u32 pixel : pixels) {
    rgb_nonzero += (pixel & 0xFFFFFF) != 0;
    alpha_nonzero += (pixel >> 24) != 0;
    for (u32 c = 0; c < 4; ++c) {
      sum[c] += (pixel >> (c * 8)) & 0xFF;
    }
  }
  const u64 count = pixels.size();
  return std::format("{} of {} pixels with color, {} with alpha, mean {:.1f} {:.1f} {:.1f} {:.1f}",
                     rgb_nonzero, count, alpha_nonzero, double(sum[0]) / count,
                     double(sum[1]) / count, double(sum[2]) / count, double(sum[3]) / count);
}

}  // namespace rex::gpu::webgpu

#if REX_PLATFORM_EMSCRIPTEN
// The page reads the latest frame through this (web/browser/index.html).
extern "C" EMSCRIPTEN_KEEPALIVE const void* rex_webgpu_frame() {
  return &rex::gpu::webgpu::web_frame;
}
#endif
