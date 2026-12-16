/**
 * @file        gpu/xenos/webgpu/webgpu_render_target_cache.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_render_target_cache.h"

#include <algorithm>
#include <cstdio>
#include <string>

#include <rex/logging/log_category.h>
#include <rex/xenos/format.h>

#include "gpu/xenos/draw_state.h"

#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/webgpu/webgpu_command_processor.h"
#include "gpu/xenos/webgpu/webgpu_shared_memory.h"
#include "gpu/xenos/webgpu/webgpu_spirv_util.h"

#include <format>

namespace rex::gpu::webgpu {

namespace shaders {
#include "../shaders/vulkan_spirv/resolve_dxt3aas1111_cs.h"
#include "../shaders/vulkan_spirv/resolve_fast_32bpp_1x2xmsaa_cs.h"
#include "../shaders/vulkan_spirv/resolve_fast_32bpp_4xmsaa_cs.h"
#include "../shaders/vulkan_spirv/resolve_fast_64bpp_1x2xmsaa_cs.h"
#include "../shaders/vulkan_spirv/resolve_fast_64bpp_4xmsaa_cs.h"
#include "../shaders/vulkan_spirv/resolve_full_128bpp_cs.h"
#include "../shaders/vulkan_spirv/resolve_full_16bpp_cs.h"
#include "../shaders/vulkan_spirv/resolve_full_32bpp_cs.h"
#include "../shaders/vulkan_spirv/resolve_full_64bpp_cs.h"
#include "../shaders/vulkan_spirv/resolve_full_8bpp_cs.h"
}  // namespace shaders

namespace {
struct ResolveCopyShaderCode {
  const u32* code;
  size_t size_bytes;
};
// In the order of draw_state::ResolveCopyShaderIndex.
const ResolveCopyShaderCode kResolveCopyShaders[] = {
    {shaders::kResolveFast32BPP1x2xMSAACS, sizeof(shaders::kResolveFast32BPP1x2xMSAACS)},
    {shaders::kResolveFast32BPP4xMSAACS, sizeof(shaders::kResolveFast32BPP4xMSAACS)},
    {shaders::kResolveFast64BPP1x2xMSAACS, sizeof(shaders::kResolveFast64BPP1x2xMSAACS)},
    {shaders::kResolveFast64BPP4xMSAACS, sizeof(shaders::kResolveFast64BPP4xMSAACS)},
    {shaders::kResolveFull8BPPCS, sizeof(shaders::kResolveFull8BPPCS)},
    {shaders::kResolveFull16BPPCS, sizeof(shaders::kResolveFull16BPPCS)},
    {shaders::kResolveFull32BPPCS, sizeof(shaders::kResolveFull32BPPCS)},
    {shaders::kResolveFull64BPPCS, sizeof(shaders::kResolveFull64BPPCS)},
    {shaders::kResolveFull128BPPCS, sizeof(shaders::kResolveFull128BPPCS)},
    {shaders::resolve_dxt3aas1111_cs, sizeof(shaders::resolve_dxt3aas1111_cs)},
};
static_assert(std::size(kResolveCopyShaders) ==
              size_t(draw_state::ResolveCopyShaderIndex::kCount));

// The prebuilt shaders bind the EDRAM at set 0 and the destination at set 1; the push constants
// become this group.
constexpr u32 kResolveCopyConstantsGroup = 2;

constexpr u32 kDumpSamplesPerGroupX = 8;
constexpr u32 kDumpSamplesPerGroupY = 16;
}  // namespace

const wgpu::TextureView& WebGPURenderTargetCache::WebGPURenderTarget::GetSampleView() {
  if (!sample_view_) {
    wgpu::TextureViewDescriptor descriptor{};
    descriptor.aspect =
        GetKey().is_depth ? wgpu::TextureAspect::DepthOnly : wgpu::TextureAspect::All;
    sample_view_ = texture_.CreateView(&descriptor);
  }
  return sample_view_;
}

const wgpu::TextureView& WebGPURenderTargetCache::WebGPURenderTarget::GetStencilSampleView() {
  if (!stencil_sample_view_) {
    wgpu::TextureViewDescriptor descriptor{};
    descriptor.aspect = wgpu::TextureAspect::StencilOnly;
    stencil_sample_view_ = texture_.CreateView(&descriptor);
  }
  return stencil_sample_view_;
}

WebGPURenderTargetCache::WebGPURenderTargetCache(WebGPUCommandProcessor& command_processor,
                                                 const xenos::RegisterFile& register_file,
                                                 const XenosSettings& settings,
                                                 IPhysicalMemory& memory)
    : RenderTargetCache(register_file, settings, memory, 1, 1),
      command_processor_(command_processor),
      memory_(memory) {}

WebGPURenderTargetCache::~WebGPURenderTargetCache() { Shutdown(); }

bool WebGPURenderTargetCache::Initialize() {
  snorm16_supported_ = command_processor_.GetProvider().GetDevice().HasFeature(
      wgpu::FeatureName::TextureFormatsTier1);
  REXGPU_INFO("WebGPU: 16-bit fixed-point render targets as {}",
              snorm16_supported_ ? "snorm" : "float16 (no texture-formats-tier1)");
  depth_float32_supported_ = command_processor_.GetProvider().GetDevice().HasFeature(
      wgpu::FeatureName::Depth32FloatStencil8);
  // RGBA16Unorm is renderable and blendable with texture-formats-tier1.
  gamma_as_unorm16_ =
      snorm16_supported_ && GetXenosSettings().gamma_render_target_as_unorm16.Get();
  REXGPU_INFO("WebGPU: gamma render targets as {}",
              gamma_as_unorm16_ ? "linear RGBA16Unorm" : "gamma RGBA8Unorm");
  InitializeCommon();
  // Compile them in the background now rather than one at a time on first use.
  for (size_t i = 0; i < std::size(kResolveCopyShaders); ++i) {
    resolve_copy_pipelines_pending_[i] = StartPrebuiltComputePipeline(
        command_processor_.GetProvider(), kResolveCopyShaders[i].code,
        kResolveCopyShaders[i].size_bytes, kResolveCopyConstantsGroup,
        draw_state::kResolveCopyShaderInfo[i].debug_name);
  }

  // A triangle covering the target; the scissor limits it to the rectangle. Color comes from the
  // blend constant (factor Constant on an output of 1), depth from the viewport depth range and
  // stencil from the reference, so one module serves every value.
  static const char kClearShader[] = R"(
@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
  return vec4f(1.0);
}
)";
  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  wgpu::ShaderSourceWGSL source{};
  source.code = kClearShader;
  wgpu::ShaderModuleDescriptor module_descriptor{};
  module_descriptor.nextInChain = &source;
  module_descriptor.label = "xe_resolve_clear";
  clear_shader_ = device.CreateShaderModule(&module_descriptor);
  wgpu::PipelineLayoutDescriptor layout_descriptor{};
  clear_pipeline_layout_ = device.CreatePipelineLayout(&layout_descriptor);

  wgpu::BufferDescriptor edram_descriptor{};
  edram_descriptor.label = "xe_edram";
  edram_descriptor.size = xenos::kEDRAMSizeBytes;
  edram_descriptor.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc |
                           wgpu::BufferUsage::CopyDst;
  edram_buffer_ = device.CreateBuffer(&edram_descriptor);

  // Shared by all transfer pipelines (automatic layouts differ between pipelines).
  wgpu::BindGroupLayoutEntry transfer_entries[2] = {};
  transfer_entries[0].binding = 0;
  transfer_entries[0].visibility = wgpu::ShaderStage::Fragment;
  transfer_entries[0].buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
  transfer_entries[1].binding = 1;
  transfer_entries[1].visibility = wgpu::ShaderStage::Fragment;
  transfer_entries[1].buffer.type = wgpu::BufferBindingType::Uniform;
  wgpu::BindGroupLayoutDescriptor transfer_group_descriptor{};
  transfer_group_descriptor.entryCount = 2;
  transfer_group_descriptor.entries = transfer_entries;
  transfer_bind_group_layout_ = device.CreateBindGroupLayout(&transfer_group_descriptor);
  wgpu::PipelineLayoutDescriptor transfer_layout_descriptor{};
  transfer_layout_descriptor.bindGroupLayoutCount = 1;
  transfer_layout_descriptor.bindGroupLayouts = &transfer_bind_group_layout_;
  transfer_pipeline_layout_ = device.CreatePipelineLayout(&transfer_layout_descriptor);
  return clear_shader_ && clear_pipeline_layout_ && edram_buffer_;
}

void WebGPURenderTargetCache::Shutdown() {
  if (clear_count_) {
    REXGPU_INFO("WebGPU: {} resolve clears, {} skipped", clear_count_, clear_skipped_count_);
    clear_count_ = 0;
  }
  if (resolve_copy_count_) {
    REXGPU_INFO("WebGPU: {} resolve copies, {} skipped", resolve_copy_count_,
                resolve_copy_skipped_count_);
    resolve_copy_count_ = 0;
  }
  dump_pipelines_.clear();
  resolve_copy_pipelines_.fill(nullptr);
  resolve_copy_pipeline_failed_.fill(false);
  if (edram_buffer_) {
    edram_buffer_.Destroy();
    edram_buffer_ = nullptr;
    transfer_load_pipelines_.clear();
    transfer_depth_pipelines_.clear();
    transfer_pipeline_layout_ = nullptr;
    transfer_bind_group_layout_ = nullptr;
  }
  clear_pipelines_.clear();
  clear_pipeline_layout_ = nullptr;
  clear_shader_ = nullptr;
  last_update_render_targets_.fill(nullptr);
  last_update_render_pass_key_ = RenderPassKey();
  ShutdownCommon();
}

wgpu::TextureFormat WebGPURenderTargetCache::GetColorFormat(
    xenos::ColorRenderTargetFormat format) const {
  switch (format) {
    case xenos::ColorRenderTargetFormat::k_8_8_8_8:
      return wgpu::TextureFormat::RGBA8Unorm;
    case xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
      // Linear in RGBA16Unorm, or gamma converted by the pixel shader in RGBA8Unorm.
      return gamma_as_unorm16_ ? wgpu::TextureFormat::RGBA16Unorm
                               : wgpu::TextureFormat::RGBA8Unorm;
    case xenos::ColorRenderTargetFormat::k_2_10_10_10:
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10:
      return wgpu::TextureFormat::RGB10A2Unorm;
    // Fixed-point 16 bits hold -32...32 scaled to -1...1 by the exponent bias. As snorm
    // (like Vulkan), the output clamps and NaN becomes 0; the float16 fallback does neither,
    // so feedback effects can run away to infinity and NaN (green frames in the intro).
    case xenos::ColorRenderTargetFormat::k_16_16_16_16:
      return snorm16_supported_ ? wgpu::TextureFormat::RGBA16Snorm
                                : wgpu::TextureFormat::RGBA16Float;
    case xenos::ColorRenderTargetFormat::k_16_16:
      return snorm16_supported_ ? wgpu::TextureFormat::RG16Snorm : wgpu::TextureFormat::RG16Float;
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
    case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
      return wgpu::TextureFormat::RGBA16Float;
    case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
      return wgpu::TextureFormat::RG16Float;
    case xenos::ColorRenderTargetFormat::k_32_FLOAT:
      return wgpu::TextureFormat::R32Float;
    case xenos::ColorRenderTargetFormat::k_32_32_FLOAT:
      return wgpu::TextureFormat::RG32Float;
    default:
      return wgpu::TextureFormat::Undefined;
  }
}

wgpu::TextureFormat WebGPURenderTargetCache::GetDepthFormat(
    xenos::DepthRenderTargetFormat format) const {
  if (format == xenos::DepthRenderTargetFormat::kD24FS8 && depth_float32_supported_) {
    return wgpu::TextureFormat::Depth32FloatStencil8;
  }
  return wgpu::TextureFormat::Depth24PlusStencil8;
}

u32 WebGPURenderTargetCache::GetMaxRenderTargetWidth() const {
  return command_processor_.GetProvider().GetLimits().maxTextureDimension2D;
}

u32 WebGPURenderTargetCache::GetMaxRenderTargetHeight() const {
  return command_processor_.GetProvider().GetLimits().maxTextureDimension2D;
}

std::unique_ptr<RenderTargetCache::RenderTarget> WebGPURenderTargetCache::CreateRenderTarget(
    RenderTargetKey key) {
  const wgpu::TextureFormat format =
      key.is_depth ? GetDepthFormat(key.GetDepthFormat()) : GetColorFormat(key.GetColorFormat());
  if (format == wgpu::TextureFormat::Undefined) {
    REXGPU_WARN("WebGPU: no host format for render target {}", key.GetDebugName());
    return nullptr;
  }
  wgpu::TextureDescriptor descriptor{};
  const std::string label = key.GetDebugName();
  descriptor.label = label.c_str();
  descriptor.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding |
                     wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst;
  descriptor.size.width = key.GetWidth() * GetDrawResolutionScaleX();
  descriptor.size.height = GetRenderTargetHeight(key.pitch_tiles_at_32bpp, key.msaa_samples);
  descriptor.size.depthOrArrayLayers = 1;
  descriptor.format = format;
  descriptor.sampleCount = GetSampleCount(key.msaa_samples);
  wgpu::Texture texture = command_processor_.GetProvider().GetDevice().CreateTexture(&descriptor);
  if (!texture) {
    return nullptr;
  }
  wgpu::TextureView view = texture.CreateView();
  // Once per guest MSAA mode: 2x is drawn as host 4x, with guessed sample positions in transfers.
  const u32 msaa_mode = std::min(static_cast<u32>(key.msaa_samples), u32(2));
  if (!(msaa_modes_logged_ & (u32(1) << msaa_mode))) {
    msaa_modes_logged_ |= u32(1) << msaa_mode;
    REXGPU_INFO("WebGPU: first render target with {}x MSAA: {} ({} host samples)",
                u32(1) << msaa_mode, label, descriptor.sampleCount);
  }
  return std::make_unique<WebGPURenderTarget>(key, std::move(texture), std::move(view));
}

bool WebGPURenderTargetCache::Update(bool is_rasterization_done,
                                     xenos::reg::RB_DEPTHCONTROL normalized_depth_control,
                                     u32 normalized_color_mask, const Shader& vertex_shader) {
  if (!RenderTargetCache::Update(is_rasterization_done, normalized_depth_control,
                                 normalized_color_mask, vertex_shader)) {
    return false;
  }
  RenderTarget* const* render_targets = GetLastUpdateAccumulatedRenderTargets();
  const std::vector<Transfer>* transfers = GetLastUpdateTransfers();
  for (u32 i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    if (render_targets[i] && !transfers[i].empty()) {
      PerformTransfers(*static_cast<WebGPURenderTarget*>(render_targets[i]), transfers[i]);
    }
  }
  RenderPassKey key;
  key.sample_count =
      GetSampleCount(GetRegisterFile().Get<xenos::reg::RB_SURFACE_INFO>().msaa_samples);
  // All attachments of a WebGPU render pass have one size; accumulated render targets of another
  // pitch are left out.
  u32 width = 0, height = 0;
  for (u32 i = 0; i < 1 + xenos::kMaxColorRenderTargets; ++i) {
    auto* render_target = static_cast<WebGPURenderTarget*>(render_targets[i]);
    last_update_render_targets_[i] = nullptr;
    if (!render_target) {
      continue;
    }
    const wgpu::Texture& texture = render_target->GetTexture();
    if (texture.GetSampleCount() != key.sample_count) {
      continue;
    }
    if (!width) {
      width = texture.GetWidth();
      height = texture.GetHeight();
    } else if (texture.GetWidth() != width || texture.GetHeight() != height) {
      continue;
    }
    last_update_render_targets_[i] = render_target;
    key.depth_and_color_used |= u32(1) << i;
    if (i) {
      key.color_formats[i - 1] = texture.GetFormat();
    } else {
      key.depth_format = texture.GetFormat();
    }
  }
  last_update_render_pass_key_ = key;
  return true;
}

bool WebGPURenderTargetCache::Resolve(WebGPUSharedMemory& shared_memory,
                                      TextureCache& texture_cache, u32& written_address_out, u32& written_length_out) {
  written_address_out = 0;
  written_length_out = 0;
  draw_state::ResolveRequest resolve_info;
  if (!draw_state::GetResolveInfo(GetXenosSettings(), GetRegisterFile(), memory_,
                                  GetDrawResolutionScaleX(), GetDrawResolutionScaleY(), false, false,
                                  resolve_info)) {
    return false;
  }
  if (!resolve_info.coordinate_info.width_div_8 || !resolve_info.height_div_8) {
    return true;
  }

  if (resolve_info.copy_dest_extent_length) {
    draw_state::ResolveCopyShaderConstants copy_constants;
    u32 group_count_x, group_count_y;
    const draw_state::ResolveCopyShaderIndex copy_shader = resolve_info.GetCopyShader(
        GetDrawResolutionScaleX(), GetDrawResolutionScaleY(), copy_constants, group_count_x,
        group_count_y);
    wgpu::ComputePipeline pipeline;
    if (copy_shader != draw_state::ResolveCopyShaderIndex::kUnknown) {
      pipeline = GetResolveCopyPipeline(copy_shader);
    }
    u32 dump_base, dump_row_length_used, dump_rows, dump_pitch;
    resolve_info.GetCopyEDRAMTileSpan(dump_base, dump_row_length_used, dump_rows, dump_pitch);
    // The dumps and the copy share one compute pass: each dispatch sees the previous one's
    // writes. The shared memory upload records copies, so it goes first, outside the pass.
    wgpu::ComputePassEncoder pass;
    if (!pipeline ||
        !shared_memory.RequestRange(resolve_info.copy_dest_extent_start,
                                    resolve_info.copy_dest_extent_length) ||
        !DumpRenderTargets(dump_base, dump_row_length_used, dump_rows, dump_pitch, &pass)) {
      ++resolve_copy_skipped_count_;
    } else {
      ++resolve_copy_count_;
      const WebGPUProvider& provider = command_processor_.GetProvider();
      const u64 alignment = command_processor_.GetProvider().GetLimits().minStorageBufferOffsetAlignment;
      const u64 dest_end = u64(resolve_info.copy_dest_extent_start) +
                           resolve_info.copy_dest_extent_length;
      const u64 binding_offset = resolve_info.copy_dest_base & ~(alignment - 1);
      const u64 binding_size =
          std::min(rex::RoundUpPow2(dest_end - binding_offset, u64(4)),
                   shared_memory.GetBuffer().GetSize() - binding_offset);
      copy_constants.dest_base -= static_cast<u32>(binding_offset);
      wgpu::Buffer constants_buffer;
      u32 constants_offset;
      if (command_processor_.AllocateStableUniform(&copy_constants, sizeof(copy_constants),
                                                      constants_buffer, constants_offset)) {
        wgpu::BindGroupEntry edram_entry{};
        edram_entry.binding = 0;
        edram_entry.buffer = edram_buffer_;
        wgpu::BindGroupEntry dest_entry{};
        dest_entry.binding = 0;
        dest_entry.buffer = shared_memory.GetBuffer();
        dest_entry.offset = binding_offset;
        dest_entry.size = binding_size;
        wgpu::BindGroupEntry constants_entry{};
        constants_entry.binding = 0;
        constants_entry.buffer = constants_buffer;
        constants_entry.offset = constants_offset;
        constants_entry.size = sizeof(copy_constants);
        const wgpu::BindGroupEntry* entries[] = {&edram_entry, &dest_entry, &constants_entry};
        wgpu::BindGroup groups[3];
        for (u32 i = 0; i < 3; ++i) {
          wgpu::BindGroupDescriptor group_descriptor{};
          group_descriptor.layout = provider.GetBindGroupLayout(pipeline, i);
          group_descriptor.entryCount = 1;
          group_descriptor.entries = entries[i];
          groups[i] = provider.CreateBindGroupCached(group_descriptor);
        }
        if (!pass) {
          pass = command_processor_.GetCommandEncoder().BeginComputePass();
        }
        pass.SetPipeline(pipeline);
        for (u32 i = 0; i < 3; ++i) {
          pass.SetBindGroup(i, groups[i]);
        }
        pass.DispatchWorkgroups(group_count_x, group_count_y, 1);
        // Textures over the written range reload, and the pages stay valid on the GPU.
        texture_cache.MarkRangeAsResolved(resolve_info.copy_dest_extent_start,
                                          resolve_info.copy_dest_extent_length);
        written_address_out = resolve_info.copy_dest_extent_start;
        written_length_out = resolve_info.copy_dest_extent_length;
      }
    }
    if (pass) {
      pass.End();
    }
  }

  ResolveClear(resolve_info);
  return true;
}

void WebGPURenderTargetCache::ResolveClear(const draw_state::ResolveRequest& resolve_info) {
  if (!resolve_info.IsClearingDepth() && !resolve_info.IsClearingColor()) {
    return;
  }
  Transfer::Rectangle rectangle;
  RenderTarget* render_targets[2];
  // False means an empty region or an error, both ignored as on Vulkan. The clear makes transfers
  // unnecessary within the rectangle, so it is cut out of them.
  if (!PrepareHostRenderTargetsResolveClear(resolve_info, rectangle, render_targets[0],
                                            clear_transfers_[0], render_targets[1],
                                            clear_transfers_[1])) {
    return;
  }
  const u64 values[2] = {
      resolve_info.rb_depth_clear,
      resolve_info.rb_color_clear | (u64(resolve_info.rb_color_clear_lo) << 32),
  };
  for (u32 i = 0; i < 2; ++i) {
    if (render_targets[i]) {
      PerformTransfers(*static_cast<WebGPURenderTarget*>(render_targets[i]), clear_transfers_[i],
                       &rectangle);
      ClearRectangle(*static_cast<WebGPURenderTarget*>(render_targets[i]), rectangle, values[i]);
    }
  }
}

wgpu::RenderPipeline WebGPURenderTargetCache::GetClearPipeline(wgpu::TextureFormat format,
                                                               u32 sample_count, bool is_depth) {
  const auto key = std::make_pair(static_cast<u32>(format), sample_count);
  auto it = clear_pipelines_.find(key);
  if (it != clear_pipelines_.end()) {
    return it->second;
  }
  wgpu::RenderPipelineDescriptor descriptor{};
  descriptor.label = "xe_resolve_clear";
  descriptor.layout = clear_pipeline_layout_;
  descriptor.vertex.module = clear_shader_;
  descriptor.vertex.entryPoint = "vs";
  descriptor.multisample.count = sample_count;
  wgpu::DepthStencilState depth_stencil{};
  wgpu::ColorTargetState target{};
  wgpu::BlendState blend{};
  wgpu::FragmentState fragment{};
  if (is_depth) {
    depth_stencil.format = format;
    depth_stencil.depthWriteEnabled = wgpu::OptionalBool::True;
    depth_stencil.depthCompare = wgpu::CompareFunction::Always;
    for (wgpu::StencilFaceState* face : {&depth_stencil.stencilFront, &depth_stencil.stencilBack}) {
      face->compare = wgpu::CompareFunction::Always;
      face->failOp = wgpu::StencilOperation::Replace;
      face->depthFailOp = wgpu::StencilOperation::Replace;
      face->passOp = wgpu::StencilOperation::Replace;
    }
    depth_stencil.stencilReadMask = 0xFF;
    depth_stencil.stencilWriteMask = 0xFF;
    descriptor.depthStencil = &depth_stencil;
  } else {
    blend.color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::Constant, wgpu::BlendFactor::Zero};
    blend.alpha = blend.color;
    target.format = format;
    target.blend = &blend;
    fragment.module = clear_shader_;
    fragment.entryPoint = "fs";
    fragment.targetCount = 1;
    fragment.targets = &target;
    descriptor.fragment = &fragment;
  }
  wgpu::RenderPipeline pipeline =
      command_processor_.GetProvider().GetDevice().CreateRenderPipeline(&descriptor);
  clear_pipelines_.emplace(key, pipeline);
  return pipeline;
}

void WebGPURenderTargetCache::ClearRectangle(WebGPURenderTarget& render_target,
                                             const Transfer::Rectangle& rectangle,
                                             u64 guest_clear_value) {
  ++clear_count_;
  const RenderTargetKey key = render_target.GetKey();
  const wgpu::Texture& texture = render_target.GetTexture();
  const u32 width = texture.GetWidth(), height = texture.GetHeight();
  const u32 x = std::min(rectangle.x_pixels * GetDrawResolutionScaleX(), width);
  const u32 y = std::min(rectangle.y_pixels * GetDrawResolutionScaleY(), height);
  const u32 rectangle_width =
      std::min(rectangle.width_pixels * GetDrawResolutionScaleX(), width - x);
  const u32 rectangle_height =
      std::min(rectangle.height_pixels * GetDrawResolutionScaleY(), height - y);
  if (!rectangle_width || !rectangle_height) {
    return;
  }

  // Clear values as the Vulkan host render target path converts them.
  wgpu::Color color = {};
  f32 depth = 0.0f;
  u32 stencil = 0;
  if (key.is_depth) {
    const u32 guest_depth = (static_cast<u32>(guest_clear_value) >> 8) & 0xFFFFFF;
    depth = key.GetDepthFormat() == xenos::DepthRenderTargetFormat::kD24S8
                ? xenos::UNorm24To32(guest_depth)
                // Float24 0...2 is stored as 0...1, see GetHostViewport.
                : xenos::Float20e4To32(guest_depth) * 0.5f;
    stencil = static_cast<u32>(guest_clear_value) & 0xFF;
  } else {
    f64 components[4] = {};
    switch (key.GetColorFormat()) {
      case xenos::ColorRenderTargetFormat::k_8_8_8_8:
      case xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
        for (u32 j = 0; j < 4; ++j) {
          components[j] = f64((guest_clear_value >> (j * 8)) & 0xFF) / 255.0;
          if (j < 3 && gamma_as_unorm16_ &&
              key.GetColorFormat() == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
            components[j] = xenos::PWLGammaToLinear(f32(components[j]));
          }
        }
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10:
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10:
        for (u32 j = 0; j < 3; ++j) {
          components[j] = f64((guest_clear_value >> (j * 10)) & 0x3FF) / 1023.0;
        }
        components[3] = f64((guest_clear_value >> 30) & 0x3) / 3.0;
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
        for (u32 j = 0; j < 3; ++j) {
          components[j] = xenos::Float7e3To32((guest_clear_value >> (j * 10)) & 0x3FF);
        }
        components[3] = f64((guest_clear_value >> 30) & 0x3) / 3.0;
        break;
      case xenos::ColorRenderTargetFormat::k_16_16:
      case xenos::ColorRenderTargetFormat::k_16_16_16_16:
        // Fixed-point -32...32, stored as float divided by 32 (the exponent bias), so the
        // guest's 16-bit value reads as snorm.
        for (u32 j = 0; j < 4; ++j) {
          components[j] = std::max(
              f64(static_cast<i16>((guest_clear_value >> (j * 16)) & 0xFFFF)) / 32767.0, -1.0);
        }
        break;
      case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
      case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
        for (u32 j = 0; j < 4; ++j) {
          components[j] =
              xenos::HalfToFloat(static_cast<u16>((guest_clear_value >> (j * 16)) & 0xFFFF));
        }
        break;
      default:
        // 32-bit float targets cannot blend, so the constant cannot reach them.
        ++clear_skipped_count_;
        return;
    }
    color = {components[0], components[1], components[2], components[3]};
  }

  wgpu::RenderPipeline pipeline =
      GetClearPipeline(texture.GetFormat(), texture.GetSampleCount(), key.is_depth);
  if (!pipeline) {
    ++clear_skipped_count_;
    return;
  }
  const wgpu::CommandEncoder& encoder = command_processor_.GetCommandEncoder();
  wgpu::RenderPassDescriptor pass_descriptor{};
  wgpu::RenderPassColorAttachment color_attachment{};
  wgpu::RenderPassDepthStencilAttachment depth_attachment{};
  // Browsers reject a non-finite clear value even when the pass loads depth (the default is NaN).
  depth_attachment.depthClearValue = 0.0f;
  if (key.is_depth) {
    depth_attachment.view = render_target.GetView();
    depth_attachment.depthLoadOp = wgpu::LoadOp::Load;
    depth_attachment.depthStoreOp = wgpu::StoreOp::Store;
    depth_attachment.stencilLoadOp = wgpu::LoadOp::Load;
    depth_attachment.stencilStoreOp = wgpu::StoreOp::Store;
    pass_descriptor.depthStencilAttachment = &depth_attachment;
  } else {
    color_attachment.view = render_target.GetView();
    color_attachment.depthSlice = wgpu::kDepthSliceUndefined;
    color_attachment.loadOp = wgpu::LoadOp::Load;
    color_attachment.storeOp = wgpu::StoreOp::Store;
    pass_descriptor.colorAttachmentCount = 1;
    pass_descriptor.colorAttachments = &color_attachment;
  }
  wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&pass_descriptor);
  pass.SetPipeline(pipeline);
  pass.SetViewport(0.0f, 0.0f, static_cast<f32>(width), static_cast<f32>(height), depth, depth);
  pass.SetScissorRect(x, y, rectangle_width, rectangle_height);
  if (key.is_depth) {
    pass.SetStencilReference(stencil);
  } else {
    pass.SetBlendConstant(&color);
  }
  pass.Draw(3);
  pass.End();
}

wgpu::ComputePipeline WebGPURenderTargetCache::GetResolveCopyPipeline(
    draw_state::ResolveCopyShaderIndex index) {
  const size_t i = static_cast<size_t>(index);
  if (resolve_copy_pipelines_[i] || resolve_copy_pipeline_failed_[i]) {
    return resolve_copy_pipelines_[i];
  }
  const ResolveCopyShaderCode& code = kResolveCopyShaders[i];
  const char* name = draw_state::kResolveCopyShaderInfo[i].debug_name;
  std::string error;
  wgpu::ComputePipeline pipeline =
      resolve_copy_pipelines_pending_[i].IsStarted()
          ? resolve_copy_pipelines_pending_[i].Take(command_processor_.GetProvider(), error)
          : CreatePrebuiltComputePipeline(command_processor_.GetProvider(), code.code,
                                          code.size_bytes, kResolveCopyConstantsGroup, name, error);
  if (!pipeline) {
    REXGPU_ERROR("WebGPU: resolve shader {} rejected: {}", name, error);
    resolve_copy_pipeline_failed_[i] = true;
    return nullptr;
  }
  resolve_copy_pipelines_[i] = pipeline;
  return pipeline;
}

wgpu::ComputePipeline WebGPURenderTargetCache::GetDumpPipeline(const RenderTargetKey& key) {
  const u32 pipeline_key = u32(key.resource_format) | (u32(key.msaa_samples) << 4) |
                           (u32(key.is_depth) << 6);
  auto it = dump_pipelines_.find(pipeline_key);
  if (it != dump_pipelines_.end()) {
    return it->second;
  }

  const bool msaa = key.msaa_samples != xenos::MSAASamples::k1X;
  const bool format_is_64bpp =
      !key.is_depth && xenos::IsColorRenderTargetFormat64bpp(key.GetColorFormat());
  const u32 tile_width =
      (xenos::kEDRAMTileWidthSamples >> u32(format_is_64bpp)) * GetDrawResolutionScaleX();
  const u32 tile_height = xenos::kEDRAMTileHeightSamples * GetDrawResolutionScaleY();

  std::string source_declarations;
  std::string load;
  std::string pack;
  const char* sample_argument = msaa ? "sample_id" : "0";
  if (key.is_depth) {
    source_declarations = std::format(
        "@group(1) @binding(0) var source : {};\n"
        "@group(1) @binding(1) var source_stencil : {};\n",
        msaa ? "texture_depth_multisampled_2d" : "texture_depth_2d",
        msaa ? "texture_multisampled_2d<u32>" : "texture_2d<u32>");
    load = std::format(
        "  let depth = textureLoad(source, coords, {0});\n"
        "  let stencil = textureLoad(source_stencil, coords, {0}).x;\n",
        sample_argument);
    if (key.GetDepthFormat() == xenos::DepthRenderTargetFormat::kD24S8) {
      // Nearest even rounding, as on Vulkan.
      pack = "  let packed = (u32(round(depth * 16777215.0)) << 8u) | stencil;\n";
    } else {
      // Float24 0...2 is stored as 0...1; the conversion remaps it back (bias 1).
      pack = std::format(
          "  let bits = bitcast<u32>(depth);\n"
          "  let denormal = (0x800000u | (bits & 0x7FFFFFu)) >> min(112u - (bits >> 23u), 24u);\n"
          "  var biased = select(bits - (111u << 23u), denormal, bits < 0x38000000u);\n"
          "  {}\n"
          "  let packed = (((biased >> 3u) & 0xFFFFFFu) << 8u) | stencil;\n",
          GetXenosSettings().depth_float24_round.Get()
              ? "biased = biased + 3u + ((biased >> 3u) & 1u);"
              : "");
    }
  } else {
    source_declarations = std::format("@group(1) @binding(0) var source : {};\n",
                                      msaa ? "texture_multisampled_2d<f32>" : "texture_2d<f32>");
    load = std::format("  let color = textureLoad(source, coords, {});\n", sample_argument);
    switch (key.GetColorFormat()) {
      case xenos::ColorRenderTargetFormat::k_8_8_8_8:
        pack = "  let packed = pack4x8unorm(color);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
        // EDRAM holds gamma; linear storage is converted.
        pack = gamma_as_unorm16_
                   ? "  let packed = pack4x8unorm(vec4f(linear_to_pwl(color.rgb), color.a));\n"
                   : "  let packed = pack4x8unorm(color);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10:
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10:
        pack =
            "  let c = vec4u(round(saturate(color) * vec4f(1023.0, 1023.0, 1023.0, 3.0)));\n"
            "  let packed = c.r | (c.g << 10u) | (c.b << 20u) | (c.a << 30u);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
        pack =
            "  let c = vec3u(to_7e3(color.r), to_7e3(color.g), to_7e3(color.b));\n"
            "  let a = u32(saturate(color.a) * 3.0 + 0.5);\n"
            "  let packed = c.r | (c.g << 10u) | (c.b << 20u) | (a << 30u);\n";
        break;
      // Fixed-point targets hold the value divided by 32 (the exponent bias): the guest's
      // 16-bit fixed-point -32...32 is that as snorm.
      case xenos::ColorRenderTargetFormat::k_16_16:
        pack = "  let packed = pack2x16snorm(color.rg);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
        pack = "  let packed = pack2x16float(color.rg);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_16_16_16_16:
        pack =
            "  let packed = pack2x16snorm(color.rg);\n"
            "  let packed_1 = pack2x16snorm(color.ba);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
        pack =
            "  let packed = pack2x16float(color.rg);\n"
            "  let packed_1 = pack2x16float(color.ba);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_32_FLOAT:
        pack = "  let packed = bitcast<u32>(color.r);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_32_32_FLOAT:
        pack =
            "  let packed = bitcast<u32>(color.r);\n"
            "  let packed_1 = bitcast<u32>(color.g);\n";
        break;
      default:
        dump_pipelines_.emplace(pipeline_key, nullptr);
        return nullptr;
    }
  }

  std::string sample_selection;
  if (msaa) {
    if (key.msaa_samples >= xenos::MSAASamples::k4X) {
      // The guest 4x sample index has the horizontal sample in bit 0 and the vertical in bit 1,
      // like the standard 4x pattern.
      sample_selection =
          "  let coords = vec2u(source_sample_x >> 1u, source_sample_y >> 1u);\n"
          "  let sample_id = (source_sample_x & 1u) | ((source_sample_y & 1u) << 1u);\n";
    } else {
      // Guest 2x runs as host 4x: the top sample is 0, the bottom one 3.
      sample_selection =
          "  let coords = vec2u(source_sample_x, source_sample_y >> 1u);\n"
          "  let sample_id = select(0u, 3u, (source_sample_y & 1u) != 0u);\n";
    }
  } else {
    sample_selection = "  let coords = vec2u(source_sample_x, source_sample_y);\n";
  }

  std::string store = format_is_64bpp ? "  edram[address * 2u] = packed;\n"
                                        "  edram[address * 2u + 1u] = packed_1;\n"
                                      : "  edram[address] = packed;\n";
  std::string code = R"(@group(0) @binding(0) var<storage, read_write> edram : array<u32>;
$SOURCE$struct Constants {
  pitches : u32,
  offsets : u32,
}
@group(2) @binding(0) var<uniform> constants : Constants;

fn to_7e3(value : f32) -> u32 {
  let bits = bitcast<u32>(clamp(value, 0.0, 31.875));
  let denormal = (0x800000u | (bits & 0x7FFFFFu)) >> min(125u - (bits >> 23u), 24u);
  let biased = select(bits - (124u << 23u), denormal, bits < 0x3E800000u);
  return ((biased + 0x7FFFu + ((biased >> 16u) & 1u)) >> 16u) & 0x3FFu;
}

// Xenos piecewise linear gamma, as xenos::PWLGammaToLinear and xenos::LinearToPWLGamma.
fn pwl_to_linear(g_in : vec3f) -> vec3f {
  let g = saturate(g_in);
  let piece_1 = g >= vec3f(64.0 / 255.0);
  let piece_2 = g >= vec3f(96.0 / 255.0);
  let piece_3 = g >= vec3f(192.0 / 255.0);
  let scale = select(select(vec3f(1.0 / 1024.0), vec3f(2.0 / 1024.0), piece_1),
                     select(vec3f(4.0 / 1024.0), vec3f(8.0 / 1024.0), piece_3), piece_2);
  let offset = select(select(vec3f(0.0), vec3f(-64.0), piece_1),
                      select(vec3f(-256.0), vec3f(-1024.0), piece_3), piece_2);
  var l = g * (255.0 * 1024.0) * scale + offset;
  l = l + trunc(l * scale);
  return l * (1.0 / 1023.0);
}

fn linear_to_pwl(l_in : vec3f) -> vec3f {
  let l = saturate(l_in);
  let piece_1 = l >= vec3f(64.0 / 1023.0);
  let piece_2 = l >= vec3f(128.0 / 1023.0);
  let piece_3 = l >= vec3f(512.0 / 1023.0);
  let scale = select(select(vec3f(1023.0), vec3f(1023.0 / 2.0), piece_1),
                     select(vec3f(1023.0 / 4.0), vec3f(1023.0 / 8.0), piece_3), piece_2);
  let offset = select(select(vec3f(0.0), vec3f(32.0 / 255.0), piece_1),
                      select(vec3f(64.0 / 255.0), vec3f(128.0 / 255.0), piece_3), piece_2);
  return trunc(l * scale) * (1.0 / 255.0) + offset;
}

@compute @workgroup_size($GROUP_X$, $GROUP_Y$)
fn main(@builtin(global_invocation_id) id : vec3u) {
  let tile_index_x = id.x / $TILE_WIDTH$u;
  let tile_sample_x = id.x % $TILE_WIDTH$u;
  let tile_index_y = id.y / $TILE_HEIGHT$u;
  let tile_sample_y = id.y % $TILE_HEIGHT$u;
  let rectangle_tile_index =
      extractBits(constants.pitches, 0u, $PITCH_BITS$u) * tile_index_y + tile_index_x;
  let edram_tile_index =
      extractBits(constants.offsets, 0u, $BASE_BITS_PLUS_1$u) + rectangle_tile_index;
  var address = $TILE_SAMPLES$u * (edram_tile_index & $TILE_COUNT_MASK$u) +
                $TILE_WIDTH$u * tile_sample_y + tile_sample_x;
$DEPTH_SWAP$  let source_tile_index =
      edram_tile_index - extractBits(constants.offsets, $BASE_BITS_PLUS_1$u, $BASE_BITS$u);
  let source_pitch_tiles = extractBits(constants.pitches, $PITCH_BITS$u, $PITCH_BITS$u);
  let source_sample_x = $TILE_WIDTH$u * (source_tile_index % source_pitch_tiles) + tile_sample_x;
  let source_sample_y = $TILE_HEIGHT$u * (source_tile_index / source_pitch_tiles) + tile_sample_y;
$SAMPLE$$LOAD$$PACK$$STORE$}
)";
  auto replace_all = [&code](const std::string& from, const std::string& to) {
    for (size_t at = code.find(from); at != std::string::npos; at = code.find(from, at)) {
      code.replace(at, from.size(), to);
      at += to.size();
    }
  };
  replace_all("$SOURCE$", source_declarations);
  replace_all("$GROUP_X$", std::to_string(kDumpSamplesPerGroupX));
  replace_all("$GROUP_Y$", std::to_string(kDumpSamplesPerGroupY));
  replace_all("$TILE_WIDTH$", std::to_string(tile_width));
  replace_all("$TILE_HEIGHT$", std::to_string(tile_height));
  replace_all("$PITCH_BITS$", std::to_string(xenos::kEDRAMPitchTilesBits));
  replace_all("$BASE_BITS_PLUS_1$", std::to_string(xenos::kEDRAMBaseTilesBits + 1));
  replace_all("$BASE_BITS$", std::to_string(xenos::kEDRAMBaseTilesBits));
  replace_all("$TILE_SAMPLES$", std::to_string(tile_width * tile_height));
  replace_all("$TILE_COUNT_MASK$", std::to_string(xenos::kEDRAMTileCount - 1));
  replace_all("$DEPTH_SWAP$",
              key.is_depth ? std::format("  // Depth swaps 40 sample columns.\n"
                                         "  address = select(address - {0}u, address + {0}u, "
                                         "tile_sample_x < {0}u);\n",
                                         tile_width / 2)
                           : std::string());
  replace_all("$SAMPLE$", sample_selection);
  replace_all("$LOAD$", load);
  replace_all("$PACK$", pack);
  replace_all("$STORE$", store);

  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  wgpu::ShaderSourceWGSL source{};
  source.code = code.c_str();
  wgpu::ShaderModuleDescriptor module_descriptor{};
  module_descriptor.nextInChain = &source;
  const std::string label = "xe_dump_" + key.GetDebugName();
  module_descriptor.label = label.c_str();
  device.PushErrorScope(wgpu::ErrorFilter::Validation);
  wgpu::ComputePipelineDescriptor descriptor{};
  descriptor.label = label.c_str();
  descriptor.compute.module = device.CreateShaderModule(&module_descriptor);
  descriptor.compute.entryPoint = "main";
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
  if (!error.empty()) {
    REXGPU_ERROR("WebGPU: dump shader for {} rejected: {}\n{}", key.GetDebugName(), error, code);
    pipeline = nullptr;
  }
  dump_pipelines_.emplace(pipeline_key, pipeline);
  return pipeline;
}

bool WebGPURenderTargetCache::DumpRenderTargets(u32 dump_base, u32 dump_row_length_used,
                                                u32 dump_rows, u32 dump_pitch,
                                                wgpu::ComputePassEncoder* shared_pass) {
  GetResolveCopyRectanglesToDump(dump_base, dump_row_length_used, dump_rows, dump_pitch,
                                 dump_rectangles_);
  if (dump_rectangles_.empty()) {
    return true;
  }
  return DumpRectangles(dump_rectangles_.data(), dump_rectangles_.size(), dump_base,
                        dump_row_length_used, dump_pitch, shared_pass);
}

bool WebGPURenderTargetCache::DumpRectangles(const ResolveCopyDumpRectangle* rectangles,
                                             size_t rectangle_count, u32 dump_base,
                                             u32 dump_row_length_used, u32 dump_pitch,
                                             wgpu::ComputePassEncoder* shared_pass) {
  const WebGPUProvider& provider = command_processor_.GetProvider();
  wgpu::ComputePassEncoder own_pass;
  wgpu::ComputePassEncoder& pass = shared_pass ? *shared_pass : own_pass;
  bool all_dumped = true;
  for (size_t rectangle_index = 0; rectangle_index < rectangle_count; ++rectangle_index) {
    const ResolveCopyDumpRectangle& rectangle = rectangles[rectangle_index];
    auto& render_target = *static_cast<WebGPURenderTarget*>(rectangle.render_target);
    const RenderTargetKey key = render_target.GetKey();
    wgpu::ComputePipeline pipeline = GetDumpPipeline(key);
    if (!pipeline) {
      all_dumped = false;
      continue;
    }
    wgpu::BindGroupEntry edram_entry{};
    edram_entry.binding = 0;
    edram_entry.buffer = edram_buffer_;
    wgpu::BindGroupDescriptor edram_group_descriptor{};
    edram_group_descriptor.layout = provider.GetBindGroupLayout(pipeline, 0);
    edram_group_descriptor.entryCount = 1;
    edram_group_descriptor.entries = &edram_entry;
    wgpu::BindGroupEntry source_entries[2] = {};
    source_entries[0].binding = 0;
    source_entries[0].textureView = render_target.GetSampleView();
    source_entries[1].binding = 1;
    if (key.is_depth) {
      source_entries[1].textureView = render_target.GetStencilSampleView();
    }
    wgpu::BindGroupDescriptor source_group_descriptor{};
    source_group_descriptor.layout = provider.GetBindGroupLayout(pipeline, 1);
    source_group_descriptor.entryCount = key.is_depth ? 2 : 1;
    source_group_descriptor.entries = source_entries;
    wgpu::BindGroup edram_group = provider.CreateBindGroupCached(edram_group_descriptor);
    wgpu::BindGroup source_group = provider.CreateBindGroupCached(source_group_descriptor);

    const u32 pitches = (dump_pitch & ((1u << xenos::kEDRAMPitchTilesBits) - 1)) |
                        (key.GetPitchTiles() << xenos::kEDRAMPitchTilesBits);
    ResolveCopyDumpRectangle::Dispatch dispatches[ResolveCopyDumpRectangle::kMaxDispatches];
    const u32 dispatch_count =
        rectangle.GetDispatches(dump_pitch, dump_row_length_used, dispatches);
    for (u32 i = 0; i < dispatch_count; ++i) {
      const ResolveCopyDumpRectangle::Dispatch& dispatch = dispatches[i];
      const u32 constants[4] = {
          pitches,
          ((dump_base + dispatch.offset) & ((1u << (xenos::kEDRAMBaseTilesBits + 1)) - 1)) |
              (key.base_tiles << (xenos::kEDRAMBaseTilesBits + 1)),
          0, 0};
      wgpu::Buffer constants_buffer;
      u32 constants_offset;
      if (!command_processor_.AllocateStableUniform(constants, sizeof(constants),
                                                       constants_buffer, constants_offset)) {
        all_dumped = false;
        continue;
      }
      wgpu::BindGroupEntry constants_entry{};
      constants_entry.binding = 0;
      constants_entry.buffer = constants_buffer;
      constants_entry.offset = constants_offset;
      constants_entry.size = sizeof(constants);
      wgpu::BindGroupDescriptor constants_group_descriptor{};
      constants_group_descriptor.layout = provider.GetBindGroupLayout(pipeline, 2);
      constants_group_descriptor.entryCount = 1;
      constants_group_descriptor.entries = &constants_entry;
      wgpu::BindGroup constants_group = provider.CreateBindGroupCached(constants_group_descriptor);
      if (!pass) {
        pass = command_processor_.GetCommandEncoder().BeginComputePass();
      }
      pass.SetPipeline(pipeline);
      pass.SetBindGroup(0, edram_group);
      pass.SetBindGroup(1, source_group);
      pass.SetBindGroup(2, constants_group);
      pass.DispatchWorkgroups(
          (GetDrawResolutionScaleX() * (xenos::kEDRAMTileWidthSamples >> u32(key.Is64bpp())) *
               dispatch.width_tiles +
           (kDumpSamplesPerGroupX - 1)) /
              kDumpSamplesPerGroupX,
          (GetDrawResolutionScaleY() * xenos::kEDRAMTileHeightSamples * dispatch.height_tiles +
           (kDumpSamplesPerGroupY - 1)) /
              kDumpSamplesPerGroupY,
          1);
    }
  }
  if (own_pass) {
    own_pass.End();
  }
  return all_dumped;
}

void WebGPURenderTargetCache::PerformTransfers(WebGPURenderTarget& dest,
                                               const std::vector<Transfer>& transfers,
                                               const Transfer::Rectangle* cutout) {
  if (transfers.empty()) {
    return;
  }
  const RenderTargetKey dest_key = dest.GetKey();
  wgpu::RenderPipeline load_pipeline;
  const std::array<wgpu::RenderPipeline, 9>* depth_pipelines = nullptr;
  if (dest_key.is_depth) {
    depth_pipelines = GetTransferDepthPipelines(dest_key);
    if (depth_pipelines) {
      load_pipeline = (*depth_pipelines)[0];
    }
  } else {
    load_pipeline = GetTransferLoadPipeline(dest_key);
  }
  if (!load_pipeline) {
    transfer_skipped_count_ += transfers.size();
    return;
  }
  const WebGPUProvider& provider = command_processor_.GetProvider();
  const wgpu::Texture& texture = dest.GetTexture();
  const u32 width = texture.GetWidth(), height = texture.GetHeight();
  // 1. Each source's part of the range, in the guest EDRAM layout, all in one compute pass: the
  // transfers into one target cover disjoint tile ranges, so the dumps don't overlap.
  std::vector<const Transfer*>& dumped = transfers_dumped_;
  dumped.clear();
  {
    wgpu::ComputePassEncoder dump_pass;
    for (const Transfer& transfer : transfers) {
      if (!transfer.source) {
        continue;
      }
      const RenderTargetKey source_key = transfer.source->GetKey();
      const u32 source_pitch = source_key.GetPitchTiles();
      const u32 length = transfer.end_tiles - transfer.start_tiles;
      if (!source_pitch || !length) {
        continue;
      }
      const u32 rows = (length + source_pitch - 1) / source_pitch;
      const ResolveCopyDumpRectangle dump_rectangle(transfer.source, 0, rows, 0,
                                                    length - (rows - 1) * source_pitch);
      if (!DumpRectangles(&dump_rectangle, 1, transfer.start_tiles, source_pitch, source_pitch,
                          &dump_pass)) {
        ++transfer_skipped_count_;
        continue;
      }
      dumped.push_back(&transfer);
    }
    if (dump_pass) {
      dump_pass.End();
    }
  }
  if (dumped.empty()) {
    return;
  }

  // 2. Unpacked into the destination over the rectangles of each range, in one render pass.
  const u32 constants[4] = {dest_key.GetPitchTiles(), dest_key.base_tiles, 0, 0};
  wgpu::Buffer constants_buffer;
  u32 constants_offset;
  if (!command_processor_.AllocateStableUniform(constants, sizeof(constants), constants_buffer,
                                                   constants_offset)) {
    transfer_skipped_count_ += dumped.size();
    return;
  }
  wgpu::BindGroupEntry entries[2] = {};
  entries[0].binding = 0;
  entries[0].buffer = edram_buffer_;
  entries[1].binding = 1;
  entries[1].buffer = constants_buffer;
  entries[1].offset = constants_offset;
  entries[1].size = sizeof(constants);
  wgpu::BindGroupDescriptor group_descriptor{};
  group_descriptor.layout = transfer_bind_group_layout_;
  group_descriptor.entryCount = 2;
  group_descriptor.entries = entries;
  const wgpu::BindGroup group = provider.CreateBindGroupCached(group_descriptor);

  wgpu::RenderPassEncoder pass;
  for (const Transfer* transfer : dumped) {
    Transfer::Rectangle rectangles[Transfer::kMaxRectanglesWithCutout];
    const u32 rectangle_count =
        transfer->GetRectangles(dest_key.base_tiles, dest_key.GetPitchTiles(),
                                dest_key.msaa_samples, dest_key.Is64bpp(), rectangles, cutout);
    if (!rectangle_count) {
      continue;
    }
    if (!pass) {
      wgpu::RenderPassColorAttachment color_attachment{};
      wgpu::RenderPassDepthStencilAttachment depth_attachment{};
      // Browsers reject a non-finite clear value even when the pass loads depth (the default is
      // NaN).
      depth_attachment.depthClearValue = 0.0f;
      wgpu::RenderPassDescriptor pass_descriptor{};
      if (dest_key.is_depth) {
        depth_attachment.view = dest.GetView();
        depth_attachment.depthLoadOp = wgpu::LoadOp::Load;
        depth_attachment.depthStoreOp = wgpu::StoreOp::Store;
        depth_attachment.stencilLoadOp = wgpu::LoadOp::Load;
        depth_attachment.stencilStoreOp = wgpu::StoreOp::Store;
        pass_descriptor.depthStencilAttachment = &depth_attachment;
      } else {
        color_attachment.view = dest.GetView();
        color_attachment.depthSlice = wgpu::kDepthSliceUndefined;
        color_attachment.loadOp = wgpu::LoadOp::Load;
        color_attachment.storeOp = wgpu::StoreOp::Store;
        pass_descriptor.colorAttachmentCount = 1;
        pass_descriptor.colorAttachments = &color_attachment;
      }
      pass = command_processor_.GetCommandEncoder().BeginRenderPass(&pass_descriptor);
      pass.SetBindGroup(0, group);
      pass.SetViewport(0.0f, 0.0f, static_cast<f32>(width), static_cast<f32>(height), 0.0f,
                       1.0f);
    }
    for (u32 i = 0; i < rectangle_count; ++i) {
      const Transfer::Rectangle& rectangle = rectangles[i];
      const u32 x = std::min(rectangle.x_pixels * GetDrawResolutionScaleX(), width);
      const u32 y = std::min(rectangle.y_pixels * GetDrawResolutionScaleY(), height);
      const u32 rectangle_width =
          std::min(rectangle.width_pixels * GetDrawResolutionScaleX(), width - x);
      const u32 rectangle_height =
          std::min(rectangle.height_pixels * GetDrawResolutionScaleY(), height - y);
      if (!rectangle_width || !rectangle_height) {
        continue;
      }
      pass.SetScissorRect(x, y, rectangle_width, rectangle_height);
      pass.SetPipeline(load_pipeline);
      if (depth_pipelines) {
        pass.SetStencilReference(0);
        pass.Draw(3);
        pass.SetStencilReference(0xFF);
        for (u32 bit = 0; bit < 8; ++bit) {
          pass.SetPipeline((*depth_pipelines)[1 + bit]);
          // The instance index carries the bit to the shader.
          pass.Draw(3, 1, 0, bit);
        }
      } else {
        pass.Draw(3);
      }
    }
    ++transfer_count_;
  }
  if (pass) {
    pass.End();
  }
}

wgpu::ShaderModule WebGPURenderTargetCache::CreateTransferShader(const RenderTargetKey& key,
                                                                 const std::string& label) {
  const bool format_is_64bpp =
      !key.is_depth && xenos::IsColorRenderTargetFormat64bpp(key.GetColorFormat());
  const u32 tile_width =
      (xenos::kEDRAMTileWidthSamples >> u32(format_is_64bpp)) * GetDrawResolutionScaleX();
  const u32 tile_height = xenos::kEDRAMTileHeightSamples * GetDrawResolutionScaleY();

  std::string unpack;
  if (key.is_depth) {
    // The EDRAM holds depth in the upper 24 bits and stencil in the lower 8.
    if (key.GetDepthFormat() == xenos::DepthRenderTargetFormat::kD24S8) {
      unpack = "  return f32(p0 >> 8u) / 16777215.0;\n";
    } else {
      // Float24 0...2 is stored as 0...1: exponent bias 111 rather than 112, as the dump.
      unpack =
          "  var mantissa = (p0 >> 8u) & 0xFFFFFu;\n"
          "  var exponent = i32(p0 >> 28u);\n"
          "  if (exponent == 0) {\n"
          "    if (mantissa == 0u) {\n"
          "      return 0.0;\n"
          "    }\n"
          "    let shift = countLeadingZeros(mantissa) - 11u;\n"
          "    mantissa = (mantissa << shift) & 0xFFFFFu;\n"
          "    exponent = 1 - i32(shift);\n"
          "  }\n"
          "  return bitcast<f32>((u32(exponent + 111) << 23u) | (mantissa << 3u));\n";
    }
  } else {
    switch (key.GetColorFormat()) {
      case xenos::ColorRenderTargetFormat::k_8_8_8_8:
        unpack = "  return unpack4x8unorm(p0);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
        // EDRAM holds gamma; linear storage is converted.
        unpack = gamma_as_unorm16_
                     ? "  let color = unpack4x8unorm(p0);\n"
                       "  return vec4f(pwl_to_linear(color.rgb), color.a);\n"
                     : "  return unpack4x8unorm(p0);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10:
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10:
        unpack =
            "  return vec4f(f32(p0 & 1023u) / 1023.0, f32((p0 >> 10u) & 1023u) / 1023.0,\n"
            "               f32((p0 >> 20u) & 1023u) / 1023.0, f32(p0 >> 30u) / 3.0);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
      case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
        unpack =
            "  return vec4f(from_7e3(p0 & 1023u), from_7e3((p0 >> 10u) & 1023u),\n"
            "               from_7e3((p0 >> 20u) & 1023u), f32(p0 >> 30u) / 3.0);\n";
        break;
      // Fixed-point 16 bits are stored as the value divided by 32: the snorm reading.
      case xenos::ColorRenderTargetFormat::k_16_16:
        unpack = "  return vec4f(unpack2x16snorm(p0), 0.0, 0.0);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
        unpack = "  return vec4f(unpack2x16float(p0), 0.0, 0.0);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_16_16_16_16:
        unpack = "  return vec4f(unpack2x16snorm(p0), unpack2x16snorm(p1));\n";
        break;
      case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
        unpack = "  return vec4f(unpack2x16float(p0), unpack2x16float(p1));\n";
        break;
      case xenos::ColorRenderTargetFormat::k_32_FLOAT:
        unpack = "  return vec4f(bitcast<f32>(p0), 0.0, 0.0, 0.0);\n";
        break;
      case xenos::ColorRenderTargetFormat::k_32_32_FLOAT:
        unpack = "  return vec4f(bitcast<f32>(p0), bitcast<f32>(p1), 0.0, 0.0);\n";
        break;
      default:
        return nullptr;
    }
  }

  // Host pixel and sample to guest sample, the inverse of the dump's sample selection.
  std::string sample_parameter, sample_coordinates;
  if (key.msaa_samples >= xenos::MSAASamples::k4X) {
    sample_parameter = ", @builtin(sample_index) sample_id : u32";
    sample_coordinates =
        "  let sample_x = (pixel.x << 1u) | (sample_id & 1u);\n"
        "  let sample_y = (pixel.y << 1u) | (sample_id >> 1u);\n";
  } else if (key.msaa_samples == xenos::MSAASamples::k2X) {
    // Guest 2x runs as host 4x: sample 0 is the top guest sample, 3 the bottom one.
    sample_parameter = ", @builtin(sample_index) sample_id : u32";
    sample_coordinates =
        "  let sample_x = pixel.x;\n"
        "  let sample_y = (pixel.y << 1u) | select(0u, 1u, sample_id >= 2u);\n";
  } else {
    sample_coordinates =
        "  let sample_x = pixel.x;\n"
        "  let sample_y = pixel.y;\n";
  }

  std::string code = std::format(
      R"(@group(0) @binding(0) var<storage, read> edram : array<u32>;
struct Constants {{
  pitch_tiles : u32,
  base_tiles : u32,
  unused_0 : u32,
  unused_1 : u32,
}}
@group(0) @binding(1) var<uniform> constants : Constants;

struct VertexOutput {{
  @builtin(position) position : vec4f,
  @location(0) @interpolate(flat) bit : u32,
}}

@vertex fn vs(@builtin(vertex_index) i : u32,
              @builtin(instance_index) instance : u32) -> VertexOutput {{
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return VertexOutput(vec4f(uv * 2.0 - 1.0, 0.0, 1.0), instance);
}}

// Xenos piecewise linear gamma, as xenos::PWLGammaToLinear and xenos::LinearToPWLGamma.
fn pwl_to_linear(g_in : vec3f) -> vec3f {{
  let g = saturate(g_in);
  let piece_1 = g >= vec3f(64.0 / 255.0);
  let piece_2 = g >= vec3f(96.0 / 255.0);
  let piece_3 = g >= vec3f(192.0 / 255.0);
  let scale = select(select(vec3f(1.0 / 1024.0), vec3f(2.0 / 1024.0), piece_1),
                     select(vec3f(4.0 / 1024.0), vec3f(8.0 / 1024.0), piece_3), piece_2);
  let offset = select(select(vec3f(0.0), vec3f(-64.0), piece_1),
                      select(vec3f(-256.0), vec3f(-1024.0), piece_3), piece_2);
  var l = g * (255.0 * 1024.0) * scale + offset;
  l = l + trunc(l * scale);
  return l * (1.0 / 1023.0);
}}

fn linear_to_pwl(l_in : vec3f) -> vec3f {{
  let l = saturate(l_in);
  let piece_1 = l >= vec3f(64.0 / 1023.0);
  let piece_2 = l >= vec3f(128.0 / 1023.0);
  let piece_3 = l >= vec3f(512.0 / 1023.0);
  let scale = select(select(vec3f(1023.0), vec3f(1023.0 / 2.0), piece_1),
                     select(vec3f(1023.0 / 4.0), vec3f(1023.0 / 8.0), piece_3), piece_2);
  let offset = select(select(vec3f(0.0), vec3f(32.0 / 255.0), piece_1),
                      select(vec3f(64.0 / 255.0), vec3f(128.0 / 255.0), piece_3), piece_2);
  return trunc(l * scale) * (1.0 / 255.0) + offset;
}}

fn from_7e3(value : u32) -> f32 {{
  let mantissa = f32(value & 0x7Fu);
  let exponent = value >> 7u;
  if (exponent == 0u) {{
    return mantissa * exp2(-9.0);
  }}
  return (1.0 + mantissa / 128.0) * exp2(f32(exponent) - 3.0);
}}

fn load_edram(position : vec4f{12}) -> vec2u {{
  let pixel = vec2u(position.xy);
{1}  let tile_x = sample_x / {2}u;
  let tile_y = sample_y / {3}u;
  let tile_sample_x = sample_x % {2}u;
  let edram_tile = constants.base_tiles + tile_y * constants.pitch_tiles + tile_x;
  var address = {4}u * (edram_tile & {5}u) + {2}u * (sample_y % {3}u) + tile_sample_x;
{6}{7}}}

fn unpack(p0 : u32, p1 : u32) -> {8} {{
{9}}}

@fragment fn fs(input : VertexOutput{0}) -> {10} {{
  let p = load_edram(input.position{11});
  return unpack(p.x, p.y);
}}

@fragment fn fs_stencil_bit(input : VertexOutput{0}) {{
  let p = load_edram(input.position{11});
  if (((p.x >> input.bit) & 1u) == 0u) {{
    discard;
  }}
}}
)",
      sample_parameter, sample_coordinates, tile_width, tile_height, tile_width * tile_height,
      xenos::kEDRAMTileCount - 1,
      key.is_depth ? std::format("  // Depth swaps 40 sample columns.\n"
                                 "  address = select(address - {0}u, address + {0}u, "
                                 "tile_sample_x < {0}u);\n",
                                 tile_width / 2)
                   : std::string(),
      format_is_64bpp ? "  return vec2u(edram[address * 2u], edram[address * 2u + 1u]);\n"
                      : "  return vec2u(edram[address], 0u);\n",
      key.is_depth ? "f32" : "vec4f", unpack,
      key.is_depth ? "@builtin(frag_depth) f32" : "@location(0) vec4f",
      sample_parameter.empty() ? "" : ", sample_id",
      sample_parameter.empty() ? "" : ", sample_id : u32");

  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  wgpu::ShaderSourceWGSL source{};
  source.code = code.c_str();
  wgpu::ShaderModuleDescriptor module_descriptor{};
  module_descriptor.nextInChain = &source;
  module_descriptor.label = label.c_str();
  device.PushErrorScope(wgpu::ErrorFilter::Validation);
  wgpu::ShaderModule module = device.CreateShaderModule(&module_descriptor);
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
  if (!error.empty()) {
    REXGPU_ERROR("WebGPU: transfer shader for {} rejected: {}\n{}", key.GetDebugName(), error,
                 code);
    return nullptr;
  }
  return module;
}

namespace {
// Creates a pipeline in an error scope; null on a validation error.
wgpu::RenderPipeline CreateCheckedRenderPipeline(const WebGPUProvider& provider,
                                                 const wgpu::RenderPipelineDescriptor& descriptor,
                                                 const std::string& what) {
  const wgpu::Device& device = provider.GetDevice();
  device.PushErrorScope(wgpu::ErrorFilter::Validation);
  wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&descriptor);
  std::string error;
  provider.GetInstance().WaitAny(
      device.PopErrorScope(wgpu::CallbackMode::WaitAnyOnly,
                           [&error](wgpu::PopErrorScopeStatus, wgpu::ErrorType type,
                                    wgpu::StringView message) {
                             if (type != wgpu::ErrorType::NoError) {
                               error.assign(message.data, message.length);
                             }
                           }),
      UINT64_MAX);
  if (!error.empty()) {
    REXGPU_ERROR("WebGPU: {} pipeline rejected: {}", what, error);
    return nullptr;
  }
  return pipeline;
}
}  // namespace

wgpu::RenderPipeline WebGPURenderTargetCache::GetTransferLoadPipeline(const RenderTargetKey& key) {
  const u32 pipeline_key = u32(key.resource_format) | (u32(key.msaa_samples) << 4);
  auto it = transfer_load_pipelines_.find(pipeline_key);
  if (it != transfer_load_pipelines_.end()) {
    return it->second;
  }
  const std::string label = "xe_transfer_" + key.GetDebugName();
  wgpu::RenderPipeline pipeline;
  wgpu::ShaderModule module = CreateTransferShader(key, label);
  if (module) {
    wgpu::ColorTargetState target{};
    target.format = GetColorFormat(key.GetColorFormat());
    wgpu::FragmentState fragment{};
    fragment.module = module;
    fragment.entryPoint = "fs";
    fragment.targetCount = 1;
    fragment.targets = &target;
    wgpu::RenderPipelineDescriptor descriptor{};
    descriptor.label = label.c_str();
    descriptor.layout = transfer_pipeline_layout_;
    descriptor.vertex.module = module;
    descriptor.vertex.entryPoint = "vs";
    descriptor.multisample.count = GetSampleCount(key.msaa_samples);
    descriptor.fragment = &fragment;
    pipeline = CreateCheckedRenderPipeline(command_processor_.GetProvider(), descriptor, label);
  }
  transfer_load_pipelines_.emplace(pipeline_key, pipeline);
  return pipeline;
}

const std::array<wgpu::RenderPipeline, 9>* WebGPURenderTargetCache::GetTransferDepthPipelines(
    const RenderTargetKey& key) {
  const u32 pipeline_key = u32(key.resource_format) | (u32(key.msaa_samples) << 4);
  auto it = transfer_depth_pipelines_.find(pipeline_key);
  if (it != transfer_depth_pipelines_.end()) {
    return it->second[0] ? &it->second : nullptr;
  }
  std::array<wgpu::RenderPipeline, 9> pipelines;
  const std::string label = "xe_transfer_" + key.GetDebugName();
  wgpu::ShaderModule module = CreateTransferShader(key, label);
  if (module) {
    for (u32 i = 0; i < 9; ++i) {
      wgpu::DepthStencilState depth_stencil{};
      depth_stencil.format = GetDepthFormat(key.GetDepthFormat());
      depth_stencil.depthWriteEnabled = i ? wgpu::OptionalBool::False : wgpu::OptionalBool::True;
      depth_stencil.depthCompare = wgpu::CompareFunction::Always;
      for (wgpu::StencilFaceState* face :
           {&depth_stencil.stencilFront, &depth_stencil.stencilBack}) {
        face->compare = wgpu::CompareFunction::Always;
        face->failOp = wgpu::StencilOperation::Replace;
        face->depthFailOp = wgpu::StencilOperation::Replace;
        face->passOp = wgpu::StencilOperation::Replace;
      }
      depth_stencil.stencilReadMask = 0xFF;
      depth_stencil.stencilWriteMask = i ? (1u << (i - 1)) : 0xFFu;
      wgpu::FragmentState fragment{};
      fragment.module = module;
      fragment.entryPoint = i ? "fs_stencil_bit" : "fs";
      wgpu::RenderPipelineDescriptor descriptor{};
      descriptor.label = label.c_str();
      descriptor.layout = transfer_pipeline_layout_;
      descriptor.vertex.module = module;
      descriptor.vertex.entryPoint = "vs";
      descriptor.multisample.count = GetSampleCount(key.msaa_samples);
      descriptor.depthStencil = &depth_stencil;
      descriptor.fragment = &fragment;
      pipelines[i] =
          CreateCheckedRenderPipeline(command_processor_.GetProvider(), descriptor, label);
      if (!pipelines[i]) {
        pipelines.fill(nullptr);
        break;
      }
    }
  }
  auto& stored = transfer_depth_pipelines_.emplace(pipeline_key, pipelines).first->second;
  return stored[0] ? &stored : nullptr;
}

}  // namespace rex::gpu::webgpu
