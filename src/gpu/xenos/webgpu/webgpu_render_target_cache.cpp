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
#include <string>

#include <rex/logging/log_category.h>
#include <rex/xenos/format.h>

#include "gpu/xenos/draw_state.h"

#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/webgpu/webgpu_command_processor.h"

namespace rex::gpu::webgpu {

WebGPURenderTargetCache::WebGPURenderTargetCache(WebGPUCommandProcessor& command_processor,
                                                 const xenos::RegisterFile& register_file,
                                                 const XenosSettings& settings,
                                                 IPhysicalMemory& memory)
    : RenderTargetCache(register_file, settings, memory, 1, 1),
      command_processor_(command_processor),
      memory_(memory) {}

WebGPURenderTargetCache::~WebGPURenderTargetCache() { Shutdown(); }

bool WebGPURenderTargetCache::Initialize() {
  depth_float32_supported_ = command_processor_.GetProvider().GetDevice().HasFeature(
      wgpu::FeatureName::Depth32FloatStencil8);
  InitializeCommon();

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
  return clear_shader_ && clear_pipeline_layout_;
}

void WebGPURenderTargetCache::Shutdown() {
  if (clear_count_) {
    REXGPU_INFO("WebGPU: {} resolve clears, {} skipped", clear_count_, clear_skipped_count_);
    clear_count_ = 0;
  }
  clear_pipelines_.clear();
  clear_pipeline_layout_ = nullptr;
  clear_shader_ = nullptr;
  last_update_render_targets_.fill(nullptr);
  last_update_render_pass_key_ = RenderPassKey();
  ShutdownCommon();
}

wgpu::TextureFormat WebGPURenderTargetCache::GetColorFormat(xenos::ColorRenderTargetFormat format) {
  switch (format) {
    case xenos::ColorRenderTargetFormat::k_8_8_8_8:
    case xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
      // Gamma is converted by the pixel shader.
      return wgpu::TextureFormat::RGBA8Unorm;
    case xenos::ColorRenderTargetFormat::k_2_10_10_10:
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_AS_10_10_10_10:
      return wgpu::TextureFormat::RGB10A2Unorm;
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
    case xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
    case xenos::ColorRenderTargetFormat::k_16_16_16_16:
    case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
      // No 16-bit normalized formats in core WebGPU: fixed-point 16 bits are stored as float,
      // scaled to -1...1 by the exponent bias like the Vulkan fallback.
      return wgpu::TextureFormat::RGBA16Float;
    case xenos::ColorRenderTargetFormat::k_16_16:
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

void WebGPURenderTargetCache::ResolveClear() {
  draw_state::ResolveRequest resolve_info;
  if (!draw_state::GetResolveInfo(GetXenosSettings(), GetRegisterFile(), memory_,
                                  GetDrawResolutionScaleX(), GetDrawResolutionScaleY(), false, false,
                                  resolve_info)) {
    return;
  }
  if (!resolve_info.coordinate_info.width_div_8 || !resolve_info.height_div_8 ||
      (!resolve_info.IsClearingDepth() && !resolve_info.IsClearingColor())) {
    return;
  }
  Transfer::Rectangle rectangle;
  RenderTarget* render_targets[2];
  // False means an empty region or an error, both ignored as on Vulkan. Ownership transfers are
  // not done yet, and a clear makes them unnecessary within the rectangle anyway.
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
      case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
      case xenos::ColorRenderTargetFormat::k_16_16_16_16:
      case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
        // All stored as float here; like the Vulkan float fallback, the bits are read as half.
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

}  // namespace rex::gpu::webgpu
