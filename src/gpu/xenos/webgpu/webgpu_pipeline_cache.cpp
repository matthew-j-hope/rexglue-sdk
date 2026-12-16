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

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include <SPIRV/spirv.hpp>

#include <rex/logging/log_category.h>
#include <rex/math.h>

#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>

#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/shared_memory.h"
#include "gpu/xenos/webgpu/webgpu_command_processor.h"
#include "gpu/xenos/webgpu/webgpu_texture_cache.h"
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
  // Fragment memexport goes to a second binding; vertex memexport runs as a compute shader.
  features.fragment_stores_and_atomics = true;
  features.fragment_memexport_separate_binding = true;
  // Texture signs and swizzles are pipeline constants: FXC took up to 28 s for a pipeline that
  // selected them at run time.
  features.texture_state_spec_constants = true;
  shader_translator_ = std::make_unique<SPIRVShaderTranslator>(
      features, /*native_2x_msaa_with_attachments=*/false,
      /*native_2x_msaa_no_attachments=*/false, /*edram_fragment_shader_interlock=*/false);
  if (!CreateBindingResources()) {
    return false;
  }
  LoadPipelineList();
  PumpPipelineList();
  return true;
}

void WebGPUPipelineCache::Shutdown() {
  if (!pipelines_.empty() || pipelines_failed_) {
    REXGPU_INFO("WebGPU: {} render pipelines created, {} failed", pipelines_.size(),
                pipelines_failed_);
    pipelines_failed_ = 0;
  }
  if (list_pipelines_started_) {
    REXGPU_INFO("WebGPU: {} of {} pipelines from the pipeline list used", list_pipelines_used_,
                list_pipelines_started_);
    list_pipelines_started_ = 0;
    list_pipelines_used_ = 0;
  }
  list_pipelines_.clear();
  list_compute_pipelines_.clear();
  list_entries_.clear();
  list_queued_.clear();
  list_index_.clear();
  list_in_flight_.clear();
  list_next_ = 0;
  pipelines_.clear();
  compute_pipelines_.clear();
  pipeline_layouts_.clear();
  texture_layouts_.clear();
  placeholder_sampler_ = nullptr;
  placeholder_view_2d_array_ = nullptr;
  placeholder_view_3d_ = nullptr;
  placeholder_view_cube_ = nullptr;
  placeholder_texture_2d_array_ = nullptr;
  placeholder_texture_3d_ = nullptr;
  placeholder_texture_cube_ = nullptr;
  empty_fragment_shader_ = nullptr;
  constants_layout_ = nullptr;
  shared_memory_layout_ = nullptr;
  shared_memory_compute_layout_ = nullptr;
  shared_memory_memexport_layout_ = nullptr;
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
  // WebGPU requires the vertex outputs to have the pixel shader inputs' sampling, so centroid is
  // chosen the same way as for the pixel shader (GetCurrentPixelShaderModification).
  modification.vertex.interpolators_centroid =
      interpolator_mask & ~xenos::GetInterpolatorSamplingPattern(
                              regs.Get<xenos::reg::RB_SURFACE_INFO>().msaa_samples,
                              regs.Get<xenos::reg::SQ_CONTEXT_MISC>().sc_sample_cntl,
                              regs.Get<xenos::reg::SQ_INTERPOLATOR_CNTL>().sampling_pattern);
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
  last_shader_pending_ = false;
  auto ready = [this](WebGPUShader::WebGPUTranslation& translation) {
    if (!translation.IsTranslated()) {
      if (!TranslateAnalyzedShader(translation)) {
        last_shader_pending_ |= translation.IsModulePending();
        return false;
      }
    } else if (!translation.GetShaderModule() && translation.IsModulePending()) {
      // Converting in the background: check whether the WGSL has arrived.
      if (translation.GetOrCreateShaderModule(command_processor_.GetProvider())) {
        ++modules_created_;
      }
    }
    if (translation.IsModulePending()) {
      last_shader_pending_ = true;
      return false;
    }
    return translation.IsValid() && bool(translation.GetShaderModule());
  };
  if (!ready(*vertex_shader)) {
    return false;
  }
  return !pixel_shader || ready(*pixel_shader);
}

bool WebGPUPipelineCache::TranslateAnalyzedShader(WebGPUShader::WebGPUTranslation& translation) {
  Shader& shader = translation.GetShader();
  const auto translation_started = std::chrono::steady_clock::now();
  const bool translated = shader_translator_->TranslateAnalyzedShader(translation);
  ++translations_;
  translation_us_ += std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - translation_started)
                         .count();
  if (!translated) {
    REXGPU_WARN("WebGPU: shader {:016X} translation failed", shader.GetUcodeDataHash());
    return false;
  }
  if (const std::string dump_path = command_processor_.GetXenosSettings().dump_shaders.Get();
      !dump_path.empty()) {
    translation.DumpTranslation(dump_path, "webgpu");
  }
  if (!translation.GetOrCreateShaderModule(command_processor_.GetProvider())) {
    if (!translation.IsModulePending()) {
      ++modules_rejected_;
    }
    return false;
  }
  ++modules_created_;
  return true;
}

namespace {

/** The identity of a vertex memexport compute pipeline: module key and texture states. */
u64 ComputeContentHash(u64 module_key, const u32* states);

wgpu::CompareFunction ToCompareFunction(xenos::CompareFunction function) {
  static constexpr wgpu::CompareFunction kMap[] = {
      wgpu::CompareFunction::Never,   wgpu::CompareFunction::Less,
      wgpu::CompareFunction::Equal,   wgpu::CompareFunction::LessEqual,
      wgpu::CompareFunction::Greater, wgpu::CompareFunction::NotEqual,
      wgpu::CompareFunction::GreaterEqual, wgpu::CompareFunction::Always,
  };
  return kMap[static_cast<u32>(function) & 7];
}

wgpu::StencilOperation ToStencilOperation(xenos::StencilOp op) {
  static constexpr wgpu::StencilOperation kMap[] = {
      wgpu::StencilOperation::Keep,           wgpu::StencilOperation::Zero,
      wgpu::StencilOperation::Replace,        wgpu::StencilOperation::IncrementClamp,
      wgpu::StencilOperation::DecrementClamp, wgpu::StencilOperation::Invert,
      wgpu::StencilOperation::IncrementWrap,  wgpu::StencilOperation::DecrementWrap,
  };
  return kMap[static_cast<u32>(op) & 7];
}

wgpu::BlendFactor ToBlendFactor(xenos::BlendFactor factor) {
  switch (factor) {
    case xenos::BlendFactor::kOne:
      return wgpu::BlendFactor::One;
    case xenos::BlendFactor::kSrcColor:
      return wgpu::BlendFactor::Src;
    case xenos::BlendFactor::kOneMinusSrcColor:
      return wgpu::BlendFactor::OneMinusSrc;
    case xenos::BlendFactor::kSrcAlpha:
      return wgpu::BlendFactor::SrcAlpha;
    case xenos::BlendFactor::kOneMinusSrcAlpha:
      return wgpu::BlendFactor::OneMinusSrcAlpha;
    case xenos::BlendFactor::kDstColor:
      return wgpu::BlendFactor::Dst;
    case xenos::BlendFactor::kOneMinusDstColor:
      return wgpu::BlendFactor::OneMinusDst;
    case xenos::BlendFactor::kDstAlpha:
      return wgpu::BlendFactor::DstAlpha;
    case xenos::BlendFactor::kOneMinusDstAlpha:
      return wgpu::BlendFactor::OneMinusDstAlpha;
    // WebGPU has no constant alpha factors: like Vulkan without them, the constant color.
    case xenos::BlendFactor::kConstantColor:
    case xenos::BlendFactor::kConstantAlpha:
      return wgpu::BlendFactor::Constant;
    case xenos::BlendFactor::kOneMinusConstantColor:
    case xenos::BlendFactor::kOneMinusConstantAlpha:
      return wgpu::BlendFactor::OneMinusConstant;
    case xenos::BlendFactor::kSrcAlphaSaturate:
      return wgpu::BlendFactor::SrcAlphaSaturated;
    default:
      return wgpu::BlendFactor::Zero;
  }
}

wgpu::BlendComponent ToBlendComponent(xenos::BlendFactor src, xenos::BlendOp op,
                                      xenos::BlendFactor dst) {
  wgpu::BlendComponent component;
  switch (op) {
    case xenos::BlendOp::kSubtract:
      component.operation = wgpu::BlendOperation::Subtract;
      break;
    case xenos::BlendOp::kMin:
      component.operation = wgpu::BlendOperation::Min;
      break;
    case xenos::BlendOp::kMax:
      component.operation = wgpu::BlendOperation::Max;
      break;
    case xenos::BlendOp::kRevSubtract:
      component.operation = wgpu::BlendOperation::ReverseSubtract;
      break;
    default:
      component.operation = wgpu::BlendOperation::Add;
  }
  if (component.operation == wgpu::BlendOperation::Min ||
      component.operation == wgpu::BlendOperation::Max) {
    // WebGPU requires One factors with min and max, which ignore the factors on the guest too.
    component.srcFactor = wgpu::BlendFactor::One;
    component.dstFactor = wgpu::BlendFactor::One;
  } else {
    component.srcFactor = ToBlendFactor(src);
    component.dstFactor = ToBlendFactor(dst);
  }
  return component;
}

bool IsBlendable(wgpu::TextureFormat format) {
  return format != wgpu::TextureFormat::R32Float && format != wgpu::TextureFormat::RG32Float;
}

}  // namespace

bool WebGPUPipelineCache::CreateBindingResources() {
  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  const wgpu::ShaderStage stages = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
  // Vertex shaders with memexport also run as compute shaders, with the same constants.
  const wgpu::ShaderStage constant_stages = stages | wgpu::ShaderStage::Compute;

  {
    wgpu::BindGroupLayoutEntry entry{};
    entry.binding = 0;
    entry.visibility = stages;
    entry.buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
    wgpu::BindGroupLayoutDescriptor descriptor{};
    descriptor.label = "xe_shared_memory";
    descriptor.entryCount = 1;
    descriptor.entries = &entry;
    shared_memory_layout_ = device.CreateBindGroupLayout(&descriptor);
  }
  {
    // Fragment memexport: stores go to a writable copy of the shared memory.
    wgpu::BindGroupLayoutEntry entries[2] = {};
    entries[0].binding = 0;
    entries[0].visibility = stages;
    entries[0].buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
    entries[1].binding = 1;
    entries[1].visibility = wgpu::ShaderStage::Fragment;
    entries[1].buffer.type = wgpu::BufferBindingType::Storage;
    wgpu::BindGroupLayoutDescriptor descriptor{};
    descriptor.label = "xe_shared_memory_memexport";
    descriptor.entryCount = 2;
    descriptor.entries = entries;
    shared_memory_memexport_layout_ = device.CreateBindGroupLayout(&descriptor);
  }
  {
    wgpu::BindGroupLayoutEntry entry{};
    entry.binding = 0;
    entry.visibility = wgpu::ShaderStage::Compute;
    entry.buffer.type = wgpu::BufferBindingType::Storage;
    wgpu::BindGroupLayoutDescriptor descriptor{};
    descriptor.label = "xe_shared_memory_compute";
    descriptor.entryCount = 1;
    descriptor.entries = &entry;
    shared_memory_compute_layout_ = device.CreateBindGroupLayout(&descriptor);
  }
  {
    wgpu::BindGroupLayoutEntry entries[SPIRVShaderTranslator::kConstantBufferCount] = {};
    for (u32 i = 0; i < SPIRVShaderTranslator::kConstantBufferCount; ++i) {
      entries[i].binding = i;
      entries[i].visibility = constant_stages;
      entries[i].buffer.type = wgpu::BufferBindingType::Uniform;
      entries[i].buffer.hasDynamicOffset = true;
    }
    wgpu::BindGroupLayoutDescriptor descriptor{};
    descriptor.label = "xe_constants";
    descriptor.entryCount = SPIRVShaderTranslator::kConstantBufferCount;
    descriptor.entries = entries;
    constants_layout_ = device.CreateBindGroupLayout(&descriptor);
  }
  {
    // Color targets that a draw does not write keep a zero write mask, needing no output.
    static const char kEmptyFragmentShader[] = "@fragment fn main() {}\n";
    wgpu::ShaderSourceWGSL source{};
    source.code = kEmptyFragmentShader;
    wgpu::ShaderModuleDescriptor descriptor{};
    descriptor.nextInChain = &source;
    descriptor.label = "xe_empty_fragment";
    empty_fragment_shader_ = device.CreateShaderModule(&descriptor);
  }
  auto create_placeholder = [&](wgpu::TextureDimension dimension, u32 layers,
                                wgpu::TextureViewDimension view_dimension, wgpu::Texture& texture,
                                wgpu::TextureView& view) {
    wgpu::TextureDescriptor descriptor{};
    descriptor.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
    descriptor.dimension = dimension;
    descriptor.size = {1, 1, layers};
    descriptor.format = wgpu::TextureFormat::RGBA8Unorm;
    texture = device.CreateTexture(&descriptor);
    // Opaque white, so textured geometry shows until there is a texture cache.
    const u32 white[6] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                          0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    wgpu::TexelCopyTextureInfo destination{};
    destination.texture = texture;
    wgpu::TexelCopyBufferLayout layout{};
    // WriteTexture, unlike buffer copies, has no row alignment.
    layout.bytesPerRow = sizeof(u32);
    layout.rowsPerImage = 1;
    command_processor_.GetProvider().GetQueue().WriteTexture(&destination, white,
                                                             sizeof(u32) * layers, &layout,
                                                             &descriptor.size);
    wgpu::TextureViewDescriptor view_descriptor{};
    view_descriptor.dimension = view_dimension;
    view = texture.CreateView(&view_descriptor);
  };
  create_placeholder(wgpu::TextureDimension::e2D, 1, wgpu::TextureViewDimension::e2DArray,
                     placeholder_texture_2d_array_, placeholder_view_2d_array_);
  create_placeholder(wgpu::TextureDimension::e3D, 1, wgpu::TextureViewDimension::e3D,
                     placeholder_texture_3d_, placeholder_view_3d_);
  create_placeholder(wgpu::TextureDimension::e2D, 6, wgpu::TextureViewDimension::Cube,
                     placeholder_texture_cube_, placeholder_view_cube_);
  placeholder_sampler_ = device.CreateSampler();
  return shared_memory_layout_ && constants_layout_ && empty_fragment_shader_ &&
         placeholder_view_2d_array_ && placeholder_view_3d_ && placeholder_view_cube_ &&
         placeholder_sampler_;
}

std::vector<u32> WebGPUPipelineCache::GetTextureLayoutKey(const WebGPUShader* shader,
                                                         bool is_pixel) {
  std::vector<u32> key;
  key.push_back(is_pixel);
  const std::vector<SPIRVShader::TranslatedTextureBinding>* textures = nullptr;
  size_t sampler_count = 0;
  if (shader) {
    textures = &shader->GetTextureBindingsAfterTranslation();
    sampler_count = shader->GetSamplerBindingsAfterTranslation().size();
  }
  key.push_back(static_cast<u32>(sampler_count));
  if (textures) {
    for (const SPIRVShader::TranslatedTextureBinding& texture : *textures) {
      key.push_back(static_cast<u32>(texture.dimension));
    }
  }
  return key;
}

const WebGPUPipelineCache::TextureLayout* WebGPUPipelineCache::GetTextureLayoutForKey(
    const std::vector<u32>& key) {
  if (key.size() < 2) {
    return nullptr;
  }
  const bool is_pixel = key[0] != 0;
  const size_t sampler_count = key[1];
  auto it = texture_layouts_.find(key);
  if (it != texture_layouts_.end()) {
    return it->second.get();
  }

  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  const size_t texture_count = key.size() - 2;
  std::vector<wgpu::BindGroupLayoutEntry> layout_entries(texture_count + sampler_count);
  std::vector<wgpu::BindGroupEntry> group_entries(texture_count + sampler_count);
  const wgpu::ShaderStage stage = is_pixel
                                      ? wgpu::ShaderStage::Fragment
                                      : wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Compute;
  for (size_t i = 0; i < texture_count; ++i) {
    wgpu::BindGroupLayoutEntry& entry = layout_entries[i];
    entry.binding = static_cast<u32>(i);
    entry.visibility = stage;
    entry.texture.sampleType = wgpu::TextureSampleType::Float;
    switch (static_cast<xenos::FetchOpDimension>(key[2 + i])) {
      case xenos::FetchOpDimension::k3DOrStacked:
        entry.texture.viewDimension = wgpu::TextureViewDimension::e3D;
        group_entries[i].textureView = placeholder_view_3d_;
        break;
      case xenos::FetchOpDimension::kCube:
        entry.texture.viewDimension = wgpu::TextureViewDimension::Cube;
        group_entries[i].textureView = placeholder_view_cube_;
        break;
      default:
        entry.texture.viewDimension = wgpu::TextureViewDimension::e2DArray;
        group_entries[i].textureView = placeholder_view_2d_array_;
    }
    group_entries[i].binding = entry.binding;
  }
  for (size_t i = 0; i < sampler_count; ++i) {
    wgpu::BindGroupLayoutEntry& entry = layout_entries[texture_count + i];
    entry.binding = static_cast<u32>(texture_count + i);
    entry.visibility = stage;
    entry.sampler.type = wgpu::SamplerBindingType::Filtering;
    group_entries[texture_count + i].binding = entry.binding;
    group_entries[texture_count + i].sampler = placeholder_sampler_;
  }
  auto layout = std::make_unique<TextureLayout>();
  wgpu::BindGroupLayoutDescriptor layout_descriptor{};
  layout_descriptor.entryCount = layout_entries.size();
  layout_descriptor.entries = layout_entries.data();
  layout->layout = device.CreateBindGroupLayout(&layout_descriptor);
  wgpu::BindGroupDescriptor group_descriptor{};
  group_descriptor.layout = layout->layout;
  group_descriptor.entryCount = group_entries.size();
  group_descriptor.entries = group_entries.data();
  layout->placeholder_bind_group = device.CreateBindGroup(&group_descriptor);
  const TextureLayout* result = layout.get();
  texture_layouts_.emplace(key, std::move(layout));
  return result;
}

wgpu::PipelineLayout WebGPUPipelineCache::GetPipelineLayout(const TextureLayout* vertex_textures,
                                                            const TextureLayout* pixel_textures,
                                                            bool pixel_memexport) {
  auto key = std::make_tuple(vertex_textures, pixel_textures, pixel_memexport);
  auto it = pipeline_layouts_.find(key);
  if (it != pipeline_layouts_.end()) {
    return it->second;
  }
  const wgpu::BindGroupLayout layouts[] = {
      pixel_memexport ? shared_memory_memexport_layout_ : shared_memory_layout_,
      constants_layout_,
      vertex_textures->layout,
      pixel_textures->layout,
  };
  static_assert(SPIRVShaderTranslator::kDescriptorSetSharedMemoryAndEDRAM == 0 &&
                SPIRVShaderTranslator::kDescriptorSetConstants == 1 &&
                SPIRVShaderTranslator::kDescriptorSetTexturesVertex == 2 &&
                SPIRVShaderTranslator::kDescriptorSetTexturesPixel == 3);
  wgpu::PipelineLayoutDescriptor descriptor{};
  descriptor.bindGroupLayoutCount = 4;
  descriptor.bindGroupLayouts = layouts;
  wgpu::PipelineLayout layout =
      command_processor_.GetProvider().GetDevice().CreatePipelineLayout(&descriptor);
  pipeline_layouts_.emplace(key, layout);
  return layout;
}

size_t WebGPUPipelineCache::PipelineKeyHasher::operator()(const PipelineKey& key) const {
  return static_cast<size_t>(XXH3_64bits(&key, sizeof(key)));
}

bool WebGPUPipelineCache::PipelineKeyEqual::operator()(const PipelineKey& a,
                                                       const PipelineKey& b) const {
  return std::memcmp(&a, &b, sizeof(PipelineKey)) == 0;
}

wgpu::RenderPipeline WebGPUPipelineCache::ConfigurePipeline(
    WebGPUShader::WebGPUTranslation* vertex_shader, WebGPUShader::WebGPUTranslation* pixel_shader,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    xenos::reg::RB_DEPTHCONTROL normalized_depth_control, u32 normalized_color_mask,
    const WebGPURenderTargetCache::RenderPassKey& render_pass_key,
    const TextureLayout*& vertex_textures_out, const TextureLayout*& pixel_textures_out) {
  const xenos::RegisterFile& regs = register_file_;
  if (!render_pass_key.depth_and_color_used) {
    // Nothing to draw to; the draw is dropped.
    return nullptr;
  }
  PipelineKey key;
  std::memset(static_cast<void*>(&key), 0, sizeof(key));
  key.vertex_translation = vertex_shader;
  key.pixel_translation = pixel_shader;
  key.depth_and_color_used = render_pass_key.depth_and_color_used;
  key.sample_count = render_pass_key.sample_count;
  key.depth_format = render_pass_key.depth_format;
  for (u32 i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    key.color_formats[i] = render_pass_key.color_formats[i];
  }

  key.strip_index_format = wgpu::IndexFormat::Undefined;
  switch (primitive_processing_result.host_primitive_type) {
    case xenos::PrimitiveType::kPointList:
      key.topology = wgpu::PrimitiveTopology::PointList;
      break;
    case xenos::PrimitiveType::kLineList:
      key.topology = wgpu::PrimitiveTopology::LineList;
      break;
    case xenos::PrimitiveType::kLineStrip:
      key.topology = wgpu::PrimitiveTopology::LineStrip;
      break;
    case xenos::PrimitiveType::kTriangleList:
    case xenos::PrimitiveType::kRectangleList:
      key.topology = wgpu::PrimitiveTopology::TriangleList;
      break;
    case xenos::PrimitiveType::kTriangleStrip:
      key.topology = wgpu::PrimitiveTopology::TriangleStrip;
      break;
    default:
      return nullptr;
  }
  if ((key.topology == wgpu::PrimitiveTopology::LineStrip ||
       key.topology == wgpu::PrimitiveTopology::TriangleStrip) &&
      primitive_processing_result.index_buffer_type !=
          PrimitiveProcessor::ProcessedIndexBufferType::kNone) {
    key.strip_index_format =
        primitive_processing_result.host_index_format == xenos::IndexFormat::kInt16
            ? wgpu::IndexFormat::Uint16
            : wgpu::IndexFormat::Uint32;
  }

  auto pa_su_sc_mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
  const bool primitive_polygonal = draw_state::IsPrimitivePolygonal(regs);
  key.cull_mode = wgpu::CullMode::None;
  key.front_face = wgpu::FrontFace::CCW;
  if (primitive_polygonal) {
    if (pa_su_sc_mode_cntl.cull_front && pa_su_sc_mode_cntl.cull_back) {
      // Nothing is drawn; IsRasterizationDone excludes this case.
      return nullptr;
    }
    key.cull_mode = pa_su_sc_mode_cntl.cull_front  ? wgpu::CullMode::Front
                    : pa_su_sc_mode_cntl.cull_back ? wgpu::CullMode::Back
                                                   : wgpu::CullMode::None;
    // As on Direct3D 12: the clip space has Y up.
    key.front_face = pa_su_sc_mode_cntl.face ? wgpu::FrontFace::CW : wgpu::FrontFace::CCW;
  }
  key.unclipped_depth = regs.Get<xenos::reg::PA_CL_CLIP_CNTL>().clip_disable &&
                        command_processor_.GetProvider().GetDevice().HasFeature(
                            wgpu::FeatureName::DepthClipControl);

  if (render_pass_key.depth_and_color_used & 1) {
    if (normalized_depth_control.z_enable) {
      key.depth_write = normalized_depth_control.z_write_enable;
      key.depth_compare = ToCompareFunction(normalized_depth_control.zfunc);
    } else {
      key.depth_compare = wgpu::CompareFunction::Always;
    }
    key.stencil_front.compare = wgpu::CompareFunction::Always;
    key.stencil_front.failOp = wgpu::StencilOperation::Keep;
    key.stencil_front.depthFailOp = wgpu::StencilOperation::Keep;
    key.stencil_front.passOp = wgpu::StencilOperation::Keep;
    key.stencil_back = key.stencil_front;
    if (normalized_depth_control.stencil_enable) {
      key.stencil_enable = 1;
      key.stencil_front.compare = ToCompareFunction(normalized_depth_control.stencilfunc);
      key.stencil_front.failOp = ToStencilOperation(normalized_depth_control.stencilfail);
      key.stencil_front.depthFailOp = ToStencilOperation(normalized_depth_control.stencilzfail);
      key.stencil_front.passOp = ToStencilOperation(normalized_depth_control.stencilzpass);
      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        key.stencil_back.compare = ToCompareFunction(normalized_depth_control.stencilfunc_bf);
        key.stencil_back.failOp = ToStencilOperation(normalized_depth_control.stencilfail_bf);
        key.stencil_back.depthFailOp =
            ToStencilOperation(normalized_depth_control.stencilzfail_bf);
        key.stencil_back.passOp = ToStencilOperation(normalized_depth_control.stencilzpass_bf);
      } else {
        key.stencil_back = key.stencil_front;
      }
      // WebGPU has one pair of masks for both faces.
      auto stencil_ref_mask = regs.Get<xenos::reg::RB_STENCILREFMASK>();
      key.stencil_read_mask = stencil_ref_mask.stencilmask;
      key.stencil_write_mask = stencil_ref_mask.stencilwritemask;
    }
    f32 depth_bias_slope, depth_bias_constant;
    draw_state::GetPreferredFacePolygonOffset(regs, primitive_polygonal, depth_bias_slope,
                                              depth_bias_constant);
    depth_bias_constant *=
        regs.Get<xenos::reg::RB_DEPTH_INFO>().depth_format == xenos::DepthRenderTargetFormat::kD24S8
            ? draw_state::kD3D10PolygonOffsetFactorUnorm24
            : draw_state::kD3D10PolygonOffsetFactorFloat24;
    key.depth_bias = static_cast<i32>(std::clamp(depth_bias_constant, -2147483520.0f,
                                                 2147483520.0f));
    key.depth_bias_slope_scale = depth_bias_slope * xenos::kPolygonOffsetScaleSubpixelUnit;
    if (key.depth_bias_slope_scale != key.depth_bias_slope_scale) {
      key.depth_bias_slope_scale = 0.0f;
    }
  }

  for (u32 i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    if (!(render_pass_key.depth_and_color_used & (u32(2) << i))) {
      continue;
    }
    PipelineKey::Target& target = key.targets[i];
    target.write_mask = pixel_shader ? (normalized_color_mask >> (i * 4)) & 0b1111 : 0;
    if (!target.write_mask) {
      continue;
    }
    auto blend_control = regs.Get<xenos::reg::RB_BLENDCONTROL>(
        xenos::reg::RB_BLENDCONTROL::kRTRegisterIndices[i]);
    target.color = ToBlendComponent(blend_control.color_srcblend, blend_control.color_comb_fcn,
                                    blend_control.color_destblend);
    target.alpha = ToBlendComponent(blend_control.alpha_srcblend, blend_control.alpha_comb_fcn,
                                    blend_control.alpha_destblend);
    const bool replace = [](const wgpu::BlendComponent& c) {
      return c.operation == wgpu::BlendOperation::Add && c.srcFactor == wgpu::BlendFactor::One &&
             c.dstFactor == wgpu::BlendFactor::Zero;
    }(target.color) && target.alpha.operation == wgpu::BlendOperation::Add &&
                         target.alpha.srcFactor == wgpu::BlendFactor::One &&
                         target.alpha.dstFactor == wgpu::BlendFactor::Zero;
    target.blend_enable = !replace && IsBlendable(render_pass_key.color_formats[i]);
    if (!target.blend_enable) {
      target.color = wgpu::BlendComponent();
      target.alpha = wgpu::BlendComponent();
    }
  }

  GetTextureStates(static_cast<const WebGPUShader*>(&vertex_shader->GetShader()),
                   key.texture_states);
  if (pixel_shader) {
    GetTextureStates(static_cast<const WebGPUShader*>(&pixel_shader->GetShader()),
                     key.texture_states);
  }
  last_pipeline_pending_ = false;
  const bool async_pipelines = command_processor_.GetProvider().GetSettings().async_pipelines.Get();
  auto it = pipelines_.find(key);
  const bool first_use = it == pipelines_.end();
  if (it == pipelines_.end() && !list_pipelines_.empty()) {
    // Started at start-up from the pipeline list: take it over, done or still compiling.
    auto listed = list_pipelines_.find(GetPipelineContentHash(
        key, vertex_shader->GetModuleKey(), pixel_shader ? pixel_shader->GetModuleKey() : 0));
    if (listed != list_pipelines_.end()) {
      Pipeline adopted;
      adopted.vertex_hash = vertex_shader->GetShader().GetUcodeDataHash();
      adopted.pixel_hash = pixel_shader ? pixel_shader->GetShader().GetUcodeDataHash() : 0;
      adopted.vertex_textures =
          GetTextureLayout(static_cast<const WebGPUShader*>(&vertex_shader->GetShader()), false);
      adopted.pixel_textures = GetTextureLayout(
          pixel_shader ? static_cast<const WebGPUShader*>(&pixel_shader->GetShader()) : nullptr,
          true);
      adopted.async = std::move(listed->second.async);
      adopted.future = listed->second.future;
      list_pipelines_.erase(listed);
      ++pipelines_pending_;
      ++list_pipelines_used_;
      RecordRenderPipeline(key, vertex_shader, pixel_shader);
      it = pipelines_.emplace(key, std::move(adopted)).first;
    }
  }
  if (it == pipelines_.end() && !list_queued_.empty()) {
    // Listed but not started yet: create it now as usual, and not again from the list.
    auto queued = list_queued_.find(GetPipelineContentHash(
        key, vertex_shader->GetModuleKey(), pixel_shader ? pixel_shader->GetModuleKey() : 0));
    if (queued != list_queued_.end()) {
      list_entries_[queued->second].consumed = true;
      list_queued_.erase(queued);
    }
  }
  if (first_use) {
    if (!list_index_.empty()) {
      FollowListEntry(GetPipelineContentHash(
          key, vertex_shader->GetModuleKey(), pixel_shader ? pixel_shader->GetModuleKey() : 0));
    }
    PumpPipelineList();
  }
  if (it != pipelines_.end()) {
    Pipeline& existing = it->second;
    if (existing.async) {
      if (!existing.async->done) {
        if (existing.future.id) {
          // From the pipeline list. Without async pipelines, and for pixel memexport (see below),
          // the draw must not be skipped: wait for it.
          const bool wait = !async_pipelines || IsPixelMemExport(pixel_shader);
          command_processor_.GetProvider().GetInstance().WaitAny(existing.future,
                                                                 wait ? UINT64_MAX : 0);
        } else {
          // Lets finished background creations call back (in the browser they complete while
          // this thread is suspended in a wait).
          command_processor_.GetProvider().GetInstance().ProcessEvents();
        }
      }
      if (!existing.async->done) {
        last_pipeline_pending_ = true;
        return nullptr;
      }
      --pipelines_pending_;
      existing.pipeline = std::move(existing.async->pipeline);
      if (!existing.pipeline) {
        if (pipelines_failed_++ < 16) {
          REXGPU_WARN("WebGPU: render pipeline for shaders {:016X}/{:016X} rejected: {}",
                      existing.vertex_hash, existing.pixel_hash, existing.async->error);
        }
      }
      existing.async.reset();
    }
    vertex_textures_out = existing.vertex_textures;
    pixel_textures_out = existing.pixel_textures;
    return existing.pipeline;
  }
  Pipeline pipeline;
  pipeline.vertex_hash = vertex_shader->GetShader().GetUcodeDataHash();
  pipeline.pixel_hash = pixel_shader ? pixel_shader->GetShader().GetUcodeDataHash() : 0;
  pipeline.vertex_textures =
      GetTextureLayout(static_cast<const WebGPUShader*>(&vertex_shader->GetShader()), false);
  pipeline.pixel_textures = GetTextureLayout(
      pixel_shader ? static_cast<const WebGPUShader*>(&pixel_shader->GetShader()) : nullptr, true);
  // A pixel shader that exports to memory is created synchronously: its draws write guest
  // memory the title may wait for (skipping a one-time draw left boot waiting forever).
  if (async_pipelines && !IsPixelMemExport(pixel_shader)) {
    pipeline.async = std::make_shared<AsyncPipeline>();
  }
  RecordRenderPipeline(key, vertex_shader, pixel_shader);
  const WebGPUShader* vertex_webgpu_shader =
      static_cast<const WebGPUShader*>(&vertex_shader->GetShader());
  const WebGPUShader* pixel_webgpu_shader =
      pixel_shader ? static_cast<const WebGPUShader*>(&pixel_shader->GetShader()) : nullptr;
  pipeline.pipeline = CreatePipeline(
      key, vertex_shader->GetShaderModule(),
      pixel_shader ? &pixel_shader->GetShaderModule() : nullptr,
      GetFetchConstantMask(vertex_webgpu_shader), GetFetchConstantMask(pixel_webgpu_shader),
      GetPipelineLayout(pipeline.vertex_textures, pipeline.pixel_textures,
                        IsPixelMemExport(pixel_shader)),
      pipeline.async, pipeline.vertex_hash, pipeline.pixel_hash);
  if (pipeline.async) {
    ++pipelines_pending_;
    last_pipeline_pending_ = true;
    pipelines_.emplace(key, std::move(pipeline));
    return nullptr;
  }
  if (!pipeline.pipeline) {
    ++pipelines_failed_;
  }
  vertex_textures_out = pipeline.vertex_textures;
  pixel_textures_out = pipeline.pixel_textures;
  wgpu::RenderPipeline result = pipeline.pipeline;
  // Failures are kept too, so the error is reported once.
  pipelines_.emplace(key, std::move(pipeline));
  return result;
}

bool WebGPUPipelineCache::IsPixelMemExport(
    const WebGPUShader::WebGPUTranslation* pixel_shader) const {
  // Fragment stores are always enabled in the translator here.
  return pixel_shader && pixel_shader->GetShader().GetMemExportEMWritten();
}

void WebGPUPipelineCache::GetTextureStates(const WebGPUShader* shader, u32* states) const {
  const TextureCache& texture_cache = command_processor_.GetWebGPUTextureCache();
  for (const SPIRVShader::TranslatedTextureBinding& binding :
       shader->GetTextureBindingsAfterTranslation()) {
    const u32 fetch_constant = binding.fetch_constant & 31;
    states[fetch_constant] = SPIRVShaderTranslator::TextureStateValue(
        texture_cache.GetActiveTextureSwizzledSigns(fetch_constant),
        texture_cache.GetActiveTextureHostSwizzle(fetch_constant));
  }
}

u32 WebGPUPipelineCache::GetFetchConstantMask(const WebGPUShader* shader) {
  u32 fetch_constants = 0;
  if (shader) {
    for (const SPIRVShader::TranslatedTextureBinding& binding :
         shader->GetTextureBindingsAfterTranslation()) {
      fetch_constants |= UINT32_C(1) << (binding.fetch_constant & 31);
    }
  }
  return fetch_constants;
}

void WebGPUPipelineCache::MakeTextureStateConstants(u32 fetch_constants, const u32* states,
                                                    std::vector<std::string>& names,
                                                    std::vector<wgpu::ConstantEntry>& entries) {
  names.clear();
  entries.clear();
  // Reserved up front: the entries point into the strings.
  names.reserve(32);
  u32 fetch_constant;
  while (rex::bit_scan_forward(fetch_constants, &fetch_constant)) {
    fetch_constants &= ~(UINT32_C(1) << fetch_constant);
    names.push_back(std::to_string(SPIRVShaderTranslator::TextureStateSpecId(fetch_constant)));
    wgpu::ConstantEntry& entry = entries.emplace_back();
    entry.key = wgpu::StringView(names.back().data(), names.back().size());
    entry.value = static_cast<double>(states[fetch_constant]);
  }
}

wgpu::ComputePipeline WebGPUPipelineCache::GetMemExportComputePipeline(
    WebGPUShader::WebGPUTranslation* vertex_shader, const TextureLayout*& vertex_textures_out) {
  const WebGPUShader* vertex_webgpu_shader =
      static_cast<const WebGPUShader*>(&vertex_shader->GetShader());
  std::pair<const void*, std::vector<u32>> compute_key(vertex_shader, std::vector<u32>(32, 0));
  GetTextureStates(vertex_webgpu_shader, compute_key.second.data());
  auto it = compute_pipelines_.find(compute_key);
  if (it != compute_pipelines_.end()) {
    vertex_textures_out = it->second.second;
    return it->second.first;
  }
  const TextureLayout* vertex_textures =
      GetTextureLayout(static_cast<const WebGPUShader*>(&vertex_shader->GetShader()), false);
  RecordComputePipeline(vertex_shader, compute_key.second.data());
  if (!list_index_.empty()) {
    FollowListEntry(ComputeContentHash(vertex_shader->GetModuleKey(), compute_key.second.data()));
  }
  if (!list_queued_.empty()) {
    auto queued = list_queued_.find(
        ComputeContentHash(vertex_shader->GetModuleKey(), compute_key.second.data()));
    if (queued != list_queued_.end()) {
      list_entries_[queued->second].consumed = true;
      list_queued_.erase(queued);
    }
  }
  if (!list_compute_pipelines_.empty()) {
    auto listed = list_compute_pipelines_.find(
        ComputeContentHash(vertex_shader->GetModuleKey(), compute_key.second.data()));
    if (listed != list_compute_pipelines_.end()) {
      std::string error;
      wgpu::ComputePipeline pipeline =
          listed->second.Take(command_processor_.GetProvider(), error);
      list_compute_pipelines_.erase(listed);
      ++list_pipelines_used_;
      if (!error.empty()) {
        REXGPU_ERROR("WebGPU: vertex shader {:016X} as compute rejected: {}",
                     vertex_shader->GetShader().GetUcodeDataHash(), error);
      }
      compute_pipelines_.emplace(std::move(compute_key),
                                 std::make_pair(pipeline, vertex_textures));
      vertex_textures_out = vertex_textures;
      return pipeline;
    }
  }
  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  const wgpu::BindGroupLayout layouts[] = {
      shared_memory_compute_layout_,
      constants_layout_,
      vertex_textures->layout,
  };
  wgpu::PipelineLayoutDescriptor layout_descriptor{};
  layout_descriptor.bindGroupLayoutCount = 3;
  layout_descriptor.bindGroupLayouts = layouts;
  wgpu::ComputePipelineDescriptor descriptor{};
  descriptor.label = "xe_vertex_memexport";
  descriptor.layout = device.CreatePipelineLayout(&layout_descriptor);
  descriptor.compute.module = vertex_shader->GetShaderModule();
  descriptor.compute.entryPoint = "main";
  std::vector<std::string> constant_names;
  std::vector<wgpu::ConstantEntry> constants;
  MakeTextureStateConstants(GetFetchConstantMask(vertex_webgpu_shader), compute_key.second.data(),
                            constant_names, constants);
  descriptor.compute.constantCount = constants.size();
  descriptor.compute.constants = constants.data();
  device.PushErrorScope(wgpu::ErrorFilter::Validation);
  const auto started = std::chrono::steady_clock::now();
  wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&descriptor);
  std::string error;
  command_processor_.GetProvider().GetInstance().WaitAny(
      device.PopErrorScope(wgpu::CallbackMode::WaitAnyOnly,
                           [&error](wgpu::PopErrorScopeStatus, wgpu::ErrorType type,
                                    wgpu::StringView message) {
                             if (type != wgpu::ErrorType::NoError) {
                               error.assign(message.data, message.length);
                             }
                           }),
      UINT64_MAX);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - started)
                      .count();
  if (ms >= 1000) {
    REXGPU_INFO("WebGPU: vertex shader {:016X} as compute took {} ms",
                vertex_shader->GetShader().GetUcodeDataHash(), ms);
  }
  if (!error.empty()) {
    REXGPU_ERROR("WebGPU: vertex shader {:016X} as compute rejected: {}",
                 vertex_shader->GetShader().GetUcodeDataHash(), error);
    pipeline = nullptr;
  }
  compute_pipelines_.emplace(std::move(compute_key), std::make_pair(pipeline, vertex_textures));
  vertex_textures_out = vertex_textures;
  return pipeline;
}

wgpu::RenderPipeline WebGPUPipelineCache::CreatePipeline(
    const PipelineKey& key, const wgpu::ShaderModule& vertex_module,
    const wgpu::ShaderModule* pixel_module, u32 vertex_fetch_constants,
    u32 pixel_fetch_constants, const wgpu::PipelineLayout& layout,
    const std::shared_ptr<AsyncPipeline>& async, u64 vertex_hash, u64 pixel_hash,
    wgpu::Future* future_out) {
  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  wgpu::RenderPipelineDescriptor descriptor{};
  descriptor.layout = layout;
  descriptor.vertex.module = vertex_module;
  descriptor.vertex.entryPoint = "main";
  std::vector<std::string> vertex_constant_names, pixel_constant_names;
  std::vector<wgpu::ConstantEntry> vertex_constants, pixel_constants;
  MakeTextureStateConstants(vertex_fetch_constants, key.texture_states, vertex_constant_names,
                            vertex_constants);
  descriptor.vertex.constantCount = vertex_constants.size();
  descriptor.vertex.constants = vertex_constants.data();

  descriptor.primitive.topology = key.topology;
  descriptor.primitive.stripIndexFormat = key.strip_index_format;
  descriptor.primitive.frontFace = key.front_face;
  descriptor.primitive.cullMode = key.cull_mode;
  descriptor.primitive.unclippedDepth = key.unclipped_depth != 0;

  wgpu::DepthStencilState depth_stencil{};
  if (key.depth_and_color_used & 1) {
    depth_stencil.format = key.depth_format;
    depth_stencil.depthWriteEnabled =
        key.depth_write ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
    depth_stencil.depthCompare = key.depth_compare;
    depth_stencil.stencilFront = key.stencil_front;
    depth_stencil.stencilBack = key.stencil_back;
    depth_stencil.stencilReadMask = key.stencil_enable ? key.stencil_read_mask : 0xFF;
    depth_stencil.stencilWriteMask = key.stencil_enable ? key.stencil_write_mask : 0;
    // Bias on lines and points is invalid in WebGPU.
    if (key.topology == wgpu::PrimitiveTopology::TriangleList ||
        key.topology == wgpu::PrimitiveTopology::TriangleStrip) {
      depth_stencil.depthBias = key.depth_bias;
      depth_stencil.depthBiasSlopeScale = key.depth_bias_slope_scale;
    }
    descriptor.depthStencil = &depth_stencil;
  }

  descriptor.multisample.count = key.sample_count;

  wgpu::ColorTargetState targets[xenos::kMaxColorRenderTargets] = {};
  wgpu::BlendState blends[xenos::kMaxColorRenderTargets] = {};
  u32 target_count = 0;
  for (u32 i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    if (!(key.depth_and_color_used & (u32(2) << i))) {
      targets[i].format = wgpu::TextureFormat::Undefined;
      continue;
    }
    target_count = i + 1;
    targets[i].format = key.color_formats[i];
    targets[i].writeMask = static_cast<wgpu::ColorWriteMask>(key.targets[i].write_mask);
    if (key.targets[i].blend_enable) {
      blends[i].color = key.targets[i].color;
      blends[i].alpha = key.targets[i].alpha;
      targets[i].blend = &blends[i];
    }
  }
  wgpu::FragmentState fragment{};
  if (pixel_module) {
    fragment.module = *pixel_module;
    MakeTextureStateConstants(pixel_fetch_constants, key.texture_states, pixel_constant_names,
                              pixel_constants);
    fragment.constantCount = pixel_constants.size();
    fragment.constants = pixel_constants.data();
  } else {
    fragment.module = empty_fragment_shader_;
  }
  fragment.entryPoint = "main";
  fragment.targetCount = target_count;
  fragment.targets = targets;
  if (pixel_module || target_count) {
    descriptor.fragment = &fragment;
  }

  if (async) {
    // The callback keeps its own reference, so it may complete after the cache is cleared.
    const auto started = std::chrono::steady_clock::now();
    const wgpu::Future future = device.CreateRenderPipelineAsync(
        &descriptor,
        future_out ? wgpu::CallbackMode::WaitAnyOnly : wgpu::CallbackMode::AllowProcessEvents,
        [async, vertex_hash, pixel_hash, started](wgpu::CreatePipelineAsyncStatus status,
                                                  wgpu::RenderPipeline result,
                                                  wgpu::StringView message) {
          const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - started)
                              .count();
          if (ms >= 1000) {
            REXGPU_INFO("WebGPU: render pipeline for shaders {:016X}/{:016X} took {} ms",
                        vertex_hash, pixel_hash, ms);
          }
          if (status == wgpu::CreatePipelineAsyncStatus::Success) {
            async->pipeline = std::move(result);
          } else {
            async->error.assign(message.data, message.length);
          }
          async->done = true;
        });
    if (future_out) {
      *future_out = future;
    }
    return nullptr;
  }
  const wgpu::Device& error_device = device;
  // Internal errors too: a backend compiler failure (FXC) is one, and binding the invalid
  // pipeline would invalidate the whole command buffer.
  error_device.PushErrorScope(wgpu::ErrorFilter::Internal);
  error_device.PushErrorScope(wgpu::ErrorFilter::Validation);
  const auto started = std::chrono::steady_clock::now();
  wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&descriptor);
  std::string error;
  const wgpu::Instance& instance = command_processor_.GetProvider().GetInstance();
  for (int scope = 0; scope < 2; ++scope) {
    instance.WaitAny(error_device.PopErrorScope(
                         wgpu::CallbackMode::WaitAnyOnly,
                         [&error](wgpu::PopErrorScopeStatus, wgpu::ErrorType type,
                                  wgpu::StringView message) {
                           if (type != wgpu::ErrorType::NoError && error.empty()) {
                             error.assign(message.data, message.length);
                           }
                         }),
                     UINT64_MAX);
  }
  // Timed after the error scopes: in the browser creation returns at once and the GPU process
  // compiles while the scopes are popped.
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - started)
                      .count();
  if (ms >= 1000) {
    REXGPU_INFO("WebGPU: render pipeline for shaders {:016X}/{:016X} took {} ms", vertex_hash,
                pixel_hash, ms);
  }
  if (!error.empty()) {
    if (pipelines_failed_ < 16) {
      REXGPU_WARN("WebGPU: render pipeline for shaders {:016X}/{:016X} rejected: {}",
                  vertex_hash, pixel_hash, error);
    }
    return nullptr;
  }
  return pipeline;
}

namespace {

std::string HexBytes(const void* data, size_t size) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string text(size * 2, '0');
  const u8* bytes = static_cast<const u8*>(data);
  for (size_t i = 0; i < size; ++i) {
    text[i * 2] = kDigits[bytes[i] >> 4];
    text[i * 2 + 1] = kDigits[bytes[i] & 15];
  }
  return text;
}

bool ParseHexBytes(const std::string& text, void* data, size_t size) {
  if (text.size() != size * 2) {
    return false;
  }
  u8* bytes = static_cast<u8*>(data);
  for (size_t i = 0; i < size; ++i) {
    const unsigned long value = std::strtoul(text.substr(i * 2, 2).c_str(), nullptr, 16);
    bytes[i] = static_cast<u8>(value);
  }
  return true;
}

u64 ParseHex64(const std::string& text) {
  return std::strtoull(text.c_str(), nullptr, 16);
}

std::string LayoutText(const std::vector<u32>& key) {
  std::string text;
  for (size_t i = 0; i < key.size(); ++i) {
    if (i) {
      text += '.';
    }
    text += std::to_string(key[i]);
  }
  return text;
}

std::vector<u32> ParseLayout(const std::string& text) {
  std::vector<u32> key;
  std::istringstream in(text);
  std::string part;
  while (std::getline(in, part, '.')) {
    key.push_back(static_cast<u32>(std::strtoul(part.c_str(), nullptr, 10)));
  }
  return key;
}

u64 ComputeContentHash(u64 module_key, const u32* states) {
  u64 content[33];
  content[0] = module_key;
  for (u32 i = 0; i < 32; ++i) {
    content[1 + i] = states[i];
  }
  return XXH3_64bits(content, sizeof(content));
}

}  // namespace

u64 WebGPUPipelineCache::GetPipelineContentHash(const PipelineKey& key, u64 vertex_module_key,
                                                u64 pixel_module_key) {
  PipelineKey stored;
  std::memcpy(static_cast<void*>(&stored), &key, sizeof(key));
  stored.vertex_translation = nullptr;
  stored.pixel_translation = nullptr;
  const u64 data[] = {XXH3_64bits(&stored, sizeof(stored)), vertex_module_key, pixel_module_key};
  return XXH3_64bits(data, sizeof(data));
}

void WebGPUPipelineCache::RecordRenderPipeline(
    const PipelineKey& key, const WebGPUShader::WebGPUTranslation* vertex_shader,
    const WebGPUShader::WebGPUTranslation* pixel_shader) {
  if (!command_processor_.GetProvider().GetSettings().pipeline_list_record.Get() ||
      !vertex_shader->GetModuleKey() || (pixel_shader && !pixel_shader->GetModuleKey())) {
    return;
  }
  const WebGPUShader* vertex_webgpu_shader =
      static_cast<const WebGPUShader*>(&vertex_shader->GetShader());
  const WebGPUShader* pixel_webgpu_shader =
      pixel_shader ? static_cast<const WebGPUShader*>(&pixel_shader->GetShader()) : nullptr;
  PipelineKey stored;
  std::memcpy(static_cast<void*>(&stored), &key, sizeof(key));
  stored.vertex_translation = nullptr;
  stored.pixel_translation = nullptr;
  REXGPU_INFO("PIPELIST2 R {:016X} {:016X} {:016X} {:016X} {} {:08X} {:08X} {} {} {}",
              vertex_shader->GetModuleKey(), pixel_shader ? pixel_shader->GetModuleKey() : 0,
              vertex_webgpu_shader->GetUcodeDataHash(),
              pixel_webgpu_shader ? pixel_webgpu_shader->GetUcodeDataHash() : 0,
              IsPixelMemExport(pixel_shader) ? 1 : 0, GetFetchConstantMask(vertex_webgpu_shader),
              GetFetchConstantMask(pixel_webgpu_shader),
              LayoutText(GetTextureLayoutKey(vertex_webgpu_shader, false)),
              LayoutText(GetTextureLayoutKey(pixel_webgpu_shader, true)),
              HexBytes(reinterpret_cast<const u8*>(&stored) + kPortableKeyOffset,
                       kPortableKeySize));
}

void WebGPUPipelineCache::RecordComputePipeline(
    const WebGPUShader::WebGPUTranslation* vertex_shader, const u32* states) {
  if (!command_processor_.GetProvider().GetSettings().pipeline_list_record.Get() ||
      !vertex_shader->GetModuleKey()) {
    return;
  }
  const WebGPUShader* vertex_webgpu_shader =
      static_cast<const WebGPUShader*>(&vertex_shader->GetShader());
  REXGPU_INFO("PIPELIST2 C {:016X} {:016X} {:08X} {} {}", vertex_shader->GetModuleKey(),
              vertex_webgpu_shader->GetUcodeDataHash(), GetFetchConstantMask(vertex_webgpu_shader),
              LayoutText(GetTextureLayoutKey(vertex_webgpu_shader, false)),
              HexBytes(states, sizeof(u32) * 32));
}

void WebGPUPipelineCache::LoadPipelineList() {
  const WebGPUProvider& provider = command_processor_.GetProvider();
  const std::string& path = provider.GetSettings().pipeline_list.Get();
  if (path.empty()) {
    return;
  }
  std::ifstream file(path);
  if (!file) {
    REXGPU_WARN("WebGPU: cannot read the pipeline list {}", path);
    return;
  }
  u32 skipped = 0;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream in(line);
    std::string tag, kind;
    in >> tag >> kind;
    if (tag != "PIPELIST2") {
      continue;
    }
    ListEntry entry;
    std::memset(static_cast<void*>(&entry.key), 0, sizeof(entry.key));
    if (kind == "R") {
      std::string vertex_key, pixel_key, vertex_hash, pixel_hash, vertex_mask, pixel_mask,
          vertex_layout, pixel_layout, key_bytes;
      u32 memexport = 0;
      in >> vertex_key >> pixel_key >> vertex_hash >> pixel_hash >> memexport >> vertex_mask >>
          pixel_mask >> vertex_layout >> pixel_layout >> key_bytes;
      // A list of another key layout has another size.
      if (!in || !ParseHexBytes(key_bytes, reinterpret_cast<u8*>(&entry.key) + kPortableKeyOffset,
                                kPortableKeySize)) {
        ++skipped;
        continue;
      }
      entry.key.vertex_translation = nullptr;
      entry.key.pixel_translation = nullptr;
      entry.vertex_module_key = ParseHex64(vertex_key);
      entry.pixel_module_key = ParseHex64(pixel_key);
      entry.vertex_hash = ParseHex64(vertex_hash);
      entry.pixel_hash = ParseHex64(pixel_hash);
      entry.pixel_memexport = memexport != 0;
      entry.vertex_fetch_constants = static_cast<u32>(ParseHex64(vertex_mask));
      entry.pixel_fetch_constants = static_cast<u32>(ParseHex64(pixel_mask));
      entry.vertex_layout = ParseLayout(vertex_layout);
      entry.pixel_layout = ParseLayout(pixel_layout);
      entry.content =
          GetPipelineContentHash(entry.key, entry.vertex_module_key, entry.pixel_module_key);
    } else if (kind == "C") {
      std::string vertex_key, vertex_hash, vertex_mask, vertex_layout, state_bytes;
      in >> vertex_key >> vertex_hash >> vertex_mask >> vertex_layout >> state_bytes;
      if (!in || !ParseHexBytes(state_bytes, entry.states, sizeof(entry.states))) {
        ++skipped;
        continue;
      }
      entry.compute = true;
      entry.vertex_module_key = ParseHex64(vertex_key);
      entry.vertex_hash = ParseHex64(vertex_hash);
      entry.vertex_fetch_constants = static_cast<u32>(ParseHex64(vertex_mask));
      entry.vertex_layout = ParseLayout(vertex_layout);
      entry.content = ComputeContentHash(entry.vertex_module_key, entry.states);
    } else {
      continue;
    }
    if (list_queued_.emplace(entry.content, list_entries_.size()).second) {
      list_index_.emplace(entry.content, list_entries_.size());
      list_entries_.push_back(std::move(entry));
    }
  }
  REXGPU_INFO("WebGPU: {} pipelines in the pipeline list {}, {} skipped", list_entries_.size(),
              path, skipped);
}

void WebGPUPipelineCache::StartListEntry(ListEntry& entry) {
  const WebGPUProvider& provider = command_processor_.GetProvider();
  const wgpu::ShaderModule vertex_module = provider.GetCachedModule(entry.vertex_module_key);
  const TextureLayout* vertex_textures = GetTextureLayoutForKey(entry.vertex_layout);
  if (!vertex_module || !vertex_textures) {
    return;
  }
  if (entry.compute) {
    const wgpu::BindGroupLayout layouts[] = {
        shared_memory_compute_layout_,
        constants_layout_,
        vertex_textures->layout,
    };
    wgpu::PipelineLayoutDescriptor layout_descriptor{};
    layout_descriptor.bindGroupLayoutCount = 3;
    layout_descriptor.bindGroupLayouts = layouts;
    wgpu::ComputePipelineDescriptor descriptor{};
    descriptor.label = "xe_vertex_memexport";
    descriptor.layout = provider.GetDevice().CreatePipelineLayout(&layout_descriptor);
    descriptor.compute.module = vertex_module;
    descriptor.compute.entryPoint = "main";
    std::vector<std::string> constant_names;
    std::vector<wgpu::ConstantEntry> constants;
    MakeTextureStateConstants(entry.vertex_fetch_constants, entry.states, constant_names,
                              constants);
    descriptor.compute.constantCount = constants.size();
    descriptor.compute.constants = constants.data();
    list_compute_pipelines_.emplace(entry.content, StartComputePipeline(provider, descriptor));
    list_in_flight_.emplace_back(entry.content, true);
    ++list_pipelines_started_;
    return;
  }
  const wgpu::ShaderModule pixel_module =
      entry.pixel_module_key ? provider.GetCachedModule(entry.pixel_module_key) : nullptr;
  const TextureLayout* pixel_textures = GetTextureLayoutForKey(entry.pixel_layout);
  if ((entry.pixel_module_key && !pixel_module) || !pixel_textures) {
    return;
  }
  ListPipeline& listed = list_pipelines_[entry.content];
  listed.async = std::make_shared<AsyncPipeline>();
  listed.vertex_hash = entry.vertex_hash;
  listed.pixel_hash = entry.pixel_hash;
  CreatePipeline(entry.key, vertex_module, entry.pixel_module_key ? &pixel_module : nullptr,
                 entry.vertex_fetch_constants, entry.pixel_fetch_constants,
                 GetPipelineLayout(vertex_textures, pixel_textures, entry.pixel_memexport),
                 listed.async, listed.vertex_hash, listed.pixel_hash, &listed.future);
  list_in_flight_.emplace_back(entry.content, false);
  ++list_pipelines_started_;
}

void WebGPUPipelineCache::FollowListEntry(u64 content) {
  auto it = list_index_.find(content);
  if (it != list_index_.end()) {
    list_next_ = it->second + 1;
  }
}

void WebGPUPipelineCache::PumpPipelineList() {
  if (list_queued_.empty() && list_in_flight_.empty()) {
    return;
  }
  const wgpu::Instance& instance = command_processor_.GetProvider().GetInstance();
  // Drop the finished ones and those the title took over.
  std::erase_if(list_in_flight_, [&](const std::pair<u64, bool>& in_flight) {
    if (in_flight.second) {
      auto it = list_compute_pipelines_.find(in_flight.first);
      if (it == list_compute_pipelines_.end()) {
        return true;
      }
      if (!it->second.IsDone()) {
        instance.WaitAny(it->second.GetFuture(), 0);
      }
      return it->second.IsDone();
    }
    auto it = list_pipelines_.find(in_flight.first);
    if (it == list_pipelines_.end()) {
      return true;
    }
    if (!it->second.async->done) {
      instance.WaitAny(it->second.future, 0);
    }
    return it->second.async->done;
  });
  const size_t parallel = static_cast<size_t>(std::max<i32>(
      1, command_processor_.GetProvider().GetSettings().pipeline_list_parallel.Get()));
  // list_queued_ holds exactly the entries not consumed yet, so a wrap always finds one.
  while (list_in_flight_.size() < parallel && !list_queued_.empty()) {
    if (list_next_ >= list_entries_.size()) {
      list_next_ = 0;
    }
    ListEntry& entry = list_entries_[list_next_++];
    if (entry.consumed) {
      continue;
    }
    entry.consumed = true;
    list_queued_.erase(entry.content);
    StartListEntry(entry);
  }
}

}  // namespace rex::gpu::webgpu
