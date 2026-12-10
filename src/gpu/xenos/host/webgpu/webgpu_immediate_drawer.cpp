/**
 * @file        gpu/xenos/host/webgpu/webgpu_immediate_drawer.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/host/webgpu/webgpu_immediate_drawer.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include <rex/logging/log_category.h>

#include "gpu/xenos/host/webgpu/webgpu_presenter.h"
#include "gpu/xenos/host/webgpu/webgpu_provider.h"

namespace rex::gpu::webgpu {

namespace {

constexpr char kOverlayShader[] = R"(
struct Constants {
  coordinate_space_size_inv_2: vec2f,
};
@group(0) @binding(0) var<uniform> constants: Constants;
@group(1) @binding(0) var overlay_texture: texture_2d<f32>;
@group(1) @binding(1) var overlay_sampler: sampler;

struct VertexInput {
  @location(0) position: vec2f,
  @location(1) texcoord: vec2f,
  @location(2) color: vec4f,
};
struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) texcoord: vec2f,
  @location(1) color: vec4f,
};

@vertex fn vs(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  let ndc = input.position * constants.coordinate_space_size_inv_2 - vec2f(1.0, 1.0);
  output.position = vec4f(ndc.x, -ndc.y, 0.0, 1.0);
  output.texcoord = input.texcoord;
  output.color = input.color;
  return output;
}

@fragment fn fs(input: VertexOutput) -> @location(0) vec4f {
  return input.color * textureSample(overlay_texture, overlay_sampler, input.texcoord);
}
)";

constexpr u64 kConstantsSize = 16;
constexpr u64 kInitialBufferSize = 1 << 20;

}  // namespace

class WebGPUImmediateDrawer::WebGPUOverlayTexture final : public OverlayTexture {
 public:
  WebGPUOverlayTexture(u32 width, u32 height, wgpu::Texture texture, wgpu::BindGroup bind_group)
      : OverlayTexture(width, height),
        texture_(std::move(texture)),
        bind_group_(std::move(bind_group)) {}

  const wgpu::BindGroup& GetBindGroup() const { return bind_group_; }

 private:
  wgpu::Texture texture_;
  wgpu::BindGroup bind_group_;
};

WebGPUImmediateDrawer::~WebGPUImmediateDrawer() = default;

std::unique_ptr<WebGPUImmediateDrawer> WebGPUImmediateDrawer::Create(
    const WebGPUProvider& provider) {
  auto drawer = std::make_unique<WebGPUImmediateDrawer>(Key{}, provider);
  if (!drawer->Initialize()) {
    return nullptr;
  }
  return drawer;
}

bool WebGPUImmediateDrawer::Initialize() {
  const wgpu::Device& device = provider_.GetDevice();
  module_ = provider_.CreateWGSLModule("overlay", kOverlayShader);

  wgpu::BindGroupLayoutEntry constants_entry{};
  constants_entry.binding = 0;
  constants_entry.visibility = wgpu::ShaderStage::Vertex;
  constants_entry.buffer.type = wgpu::BufferBindingType::Uniform;
  constants_entry.buffer.hasDynamicOffset = true;
  constants_entry.buffer.minBindingSize = kConstantsSize;
  wgpu::BindGroupLayoutDescriptor constants_layout_descriptor{};
  constants_layout_descriptor.entryCount = 1;
  constants_layout_descriptor.entries = &constants_entry;
  constants_layout_ = device.CreateBindGroupLayout(&constants_layout_descriptor);

  std::array<wgpu::BindGroupLayoutEntry, 2> texture_entries{};
  texture_entries[0].binding = 0;
  texture_entries[0].visibility = wgpu::ShaderStage::Fragment;
  texture_entries[0].texture.sampleType = wgpu::TextureSampleType::Float;
  texture_entries[0].texture.viewDimension = wgpu::TextureViewDimension::e2D;
  texture_entries[1].binding = 1;
  texture_entries[1].visibility = wgpu::ShaderStage::Fragment;
  texture_entries[1].sampler.type = wgpu::SamplerBindingType::Filtering;
  wgpu::BindGroupLayoutDescriptor texture_layout_descriptor{};
  texture_layout_descriptor.entryCount = texture_entries.size();
  texture_layout_descriptor.entries = texture_entries.data();
  texture_layout_ = device.CreateBindGroupLayout(&texture_layout_descriptor);

  std::array<wgpu::BindGroupLayout, 2> layouts = {constants_layout_, texture_layout_};
  wgpu::PipelineLayoutDescriptor pipeline_layout_descriptor{};
  pipeline_layout_descriptor.bindGroupLayoutCount = layouts.size();
  pipeline_layout_descriptor.bindGroupLayouts = layouts.data();
  pipeline_layout_ = device.CreatePipelineLayout(&pipeline_layout_descriptor);

  for (u32 linear = 0; linear < 2; ++linear) {
    for (u32 repeat = 0; repeat < 2; ++repeat) {
      wgpu::SamplerDescriptor descriptor{};
      const wgpu::FilterMode filter = linear ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
      const wgpu::AddressMode address =
          repeat ? wgpu::AddressMode::Repeat : wgpu::AddressMode::ClampToEdge;
      descriptor.magFilter = filter;
      descriptor.minFilter = filter;
      descriptor.addressModeU = address;
      descriptor.addressModeV = address;
      samplers_[linear][repeat] = device.CreateSampler(&descriptor);
    }
  }

  static const u8 kWhite[4] = {0xFF, 0xFF, 0xFF, 0xFF};
  auto white = CreateTexture(1, 1, OverlayTextureFilter::kNearest, false, kWhite);
  if (!white) {
    return false;
  }
  white_texture_ = std::move(white.value());
  return true;
}

Result<std::unique_ptr<OverlayTexture>> WebGPUImmediateDrawer::CreateTexture(
    u32 width, u32 height, OverlayTextureFilter filter, bool repeat, std::span<const u8> rgba8) {
  if (!width || !height || rgba8.size() < size_t(width) * height * 4) {
    return Err<std::unique_ptr<OverlayTexture>>(ErrorCategory::kValidation, "overlay texture size");
  }
  const wgpu::Device& device = provider_.GetDevice();
  wgpu::TextureDescriptor descriptor{};
  descriptor.label = "overlay";
  descriptor.size = {width, height, 1};
  descriptor.format = wgpu::TextureFormat::RGBA8Unorm;
  descriptor.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
  wgpu::Texture texture = device.CreateTexture(&descriptor);
  if (!texture) {
    return Err<std::unique_ptr<OverlayTexture>>(ErrorCategory::kPlatform,
                                                 "overlay texture creation");
  }
  wgpu::TexelCopyTextureInfo destination{};
  destination.texture = texture;
  wgpu::TexelCopyBufferLayout layout{};
  layout.bytesPerRow = width * 4;
  layout.rowsPerImage = height;
  wgpu::Extent3D size = {width, height, 1};
  provider_.GetQueue().WriteTexture(&destination, rgba8.data(), size_t(width) * height * 4, &layout,
                                    &size);

  std::array<wgpu::BindGroupEntry, 2> entries{};
  entries[0].binding = 0;
  entries[0].textureView = texture.CreateView();
  entries[1].binding = 1;
  entries[1].sampler = samplers_[filter == OverlayTextureFilter::kLinear][repeat ? 1 : 0];
  wgpu::BindGroupDescriptor bind_group_descriptor{};
  bind_group_descriptor.layout = texture_layout_;
  bind_group_descriptor.entryCount = entries.size();
  bind_group_descriptor.entries = entries.data();
  wgpu::BindGroup bind_group = device.CreateBindGroup(&bind_group_descriptor);
  return std::unique_ptr<OverlayTexture>(
      new WebGPUOverlayTexture(width, height, std::move(texture), std::move(bind_group)));
}

wgpu::RenderPipeline WebGPUImmediateDrawer::GetPipeline(wgpu::TextureFormat format,
                                                        OverlayPrimitive primitive) {
  if (pipeline_format_ != format) {
    pipelines_ = {};
    pipeline_format_ = format;
  }
  const size_t index = primitive == OverlayPrimitive::kLines ? 1 : 0;
  if (pipelines_[index]) {
    return pipelines_[index];
  }
  std::array<wgpu::VertexAttribute, 3> attributes{};
  attributes[0].format = wgpu::VertexFormat::Float32x2;
  attributes[0].offset = offsetof(OverlayVertex, x);
  attributes[0].shaderLocation = 0;
  attributes[1].format = wgpu::VertexFormat::Float32x2;
  attributes[1].offset = offsetof(OverlayVertex, u);
  attributes[1].shaderLocation = 1;
  attributes[2].format = wgpu::VertexFormat::Unorm8x4;
  attributes[2].offset = offsetof(OverlayVertex, color);
  attributes[2].shaderLocation = 2;
  wgpu::VertexBufferLayout vertex_layout{};
  vertex_layout.stepMode = wgpu::VertexStepMode::Vertex;
  vertex_layout.arrayStride = sizeof(OverlayVertex);
  vertex_layout.attributeCount = attributes.size();
  vertex_layout.attributes = attributes.data();

  wgpu::BlendState blend{};
  blend.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
  blend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
  blend.color.operation = wgpu::BlendOperation::Add;
  blend.alpha.srcFactor = wgpu::BlendFactor::One;
  blend.alpha.dstFactor = wgpu::BlendFactor::One;
  blend.alpha.operation = wgpu::BlendOperation::Add;
  wgpu::ColorTargetState color_target{};
  color_target.format = format;
  color_target.blend = &blend;
  wgpu::FragmentState fragment{};
  fragment.module = module_;
  fragment.entryPoint = "fs";
  fragment.targetCount = 1;
  fragment.targets = &color_target;

  wgpu::RenderPipelineDescriptor descriptor{};
  descriptor.label = "overlay";
  descriptor.layout = pipeline_layout_;
  descriptor.vertex.module = module_;
  descriptor.vertex.entryPoint = "vs";
  descriptor.vertex.bufferCount = 1;
  descriptor.vertex.buffers = &vertex_layout;
  descriptor.primitive.topology = primitive == OverlayPrimitive::kLines
                                      ? wgpu::PrimitiveTopology::LineList
                                      : wgpu::PrimitiveTopology::TriangleList;
  descriptor.fragment = &fragment;
  pipelines_[index] = provider_.GetDevice().CreateRenderPipeline(&descriptor);
  return pipelines_[index];
}

u64 WebGPUImmediateDrawer::Allocate(u64 size, u64 alignment) {
  u64 offset = (buffer_used_ + alignment - 1) & ~(alignment - 1);
  if (!buffer_ || offset + size > buffer_.GetSize()) {
    // Draws already recorded keep the old buffer alive.
    u64 new_size = buffer_ ? buffer_.GetSize() * 2 : kInitialBufferSize;
    while (new_size < size + 256) {
      new_size *= 2;
    }
    wgpu::BufferDescriptor descriptor{};
    descriptor.label = "overlay geometry";
    descriptor.size = new_size;
    descriptor.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::Index |
                       wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
    buffer_ = provider_.GetDevice().CreateBuffer(&descriptor);
    wgpu::BindGroupEntry entry{};
    entry.binding = 0;
    entry.buffer = buffer_;
    entry.size = kConstantsSize;
    wgpu::BindGroupDescriptor bind_group_descriptor{};
    bind_group_descriptor.layout = constants_layout_;
    bind_group_descriptor.entryCount = 1;
    bind_group_descriptor.entries = &entry;
    constants_bind_group_ = provider_.GetDevice().CreateBindGroup(&bind_group_descriptor);
    offset = 0;
  }
  buffer_used_ = offset + size;
  return offset;
}

void WebGPUImmediateDrawer::Begin(OverlayDrawContext& context, f32 width, f32 height) {
  OverlayDrawer::Begin(context, width, height);
  context_ = static_cast<WebGPUOverlayDrawContext*>(&context);
  if (context_->GetPaintIndex() != paint_index_) {
    paint_index_ = context_->GetPaintIndex();
    buffer_used_ = 0;
  }
  const f32 constants[4] = {2.0f / GetCoordinateSpaceWidth(), 2.0f / GetCoordinateSpaceHeight(),
                            0.0f, 0.0f};
  const u64 offset = Allocate(kConstantsSize, provider_.GetLimits().minUniformBufferOffsetAlignment);
  provider_.GetQueue().WriteBuffer(buffer_, offset, constants, sizeof(constants));
  const u32 dynamic_offset = static_cast<u32>(offset);
  context_->GetPass().SetBindGroup(0, constants_bind_group_, 1, &dynamic_offset);
}

void WebGPUImmediateDrawer::BeginBatch(const OverlayBatch& batch) {
  REX_ASSERT(context_ != nullptr);
  batch_open_ = false;
  if (batch.vertices.empty()) {
    return;
  }
  const wgpu::RenderPassEncoder& pass = context_->GetPass();
  const u64 vertex_size = batch.vertices.size_bytes();
  // Allocated together so a buffer growth cannot separate them.
  const u64 index_size = (batch.indices.size_bytes() + 3) & ~u64(3);
  const u64 vertex_offset = Allocate(vertex_size + index_size, 4);
  const u64 index_offset = vertex_offset + vertex_size;
  const wgpu::Queue& queue = provider_.GetQueue();
  queue.WriteBuffer(buffer_, vertex_offset, batch.vertices.data(), vertex_size);
  pass.SetVertexBuffer(0, buffer_, vertex_offset, vertex_size);
  batch_has_indices_ = !batch.indices.empty();
  if (batch_has_indices_) {
    if (batch.indices.size_bytes() == index_size) {
      queue.WriteBuffer(buffer_, index_offset, batch.indices.data(), index_size);
    } else {
      std::vector<u16> padded(batch.indices.begin(), batch.indices.end());
      padded.push_back(0);
      queue.WriteBuffer(buffer_, index_offset, padded.data(), index_size);
    }
    pass.SetIndexBuffer(buffer_, wgpu::IndexFormat::Uint16, index_offset,
                        batch.indices.size_bytes());
  }
  batch_open_ = true;
}

void WebGPUImmediateDrawer::Draw(const OverlayDraw& draw) {
  if (!batch_open_ || !draw.count) {
    return;
  }
  u32 left, top, width, height;
  if (!ScissorToRenderTarget(draw, left, top, width, height)) {
    return;
  }
  const wgpu::RenderPassEncoder& pass = context_->GetPass();
  pass.SetScissorRect(left, top, width, height);
  pass.SetPipeline(GetPipeline(context_->GetFormat(), draw.primitive));
  const auto* texture = static_cast<const WebGPUOverlayTexture*>(
      draw.texture ? draw.texture : white_texture_.get());
  pass.SetBindGroup(1, texture->GetBindGroup());
  if (batch_has_indices_) {
    pass.DrawIndexed(draw.count, 1, draw.index_offset, draw.base_vertex);
  } else {
    pass.Draw(draw.count, 1, static_cast<u32>(draw.base_vertex));
  }
}

void WebGPUImmediateDrawer::EndBatch() {
  batch_open_ = false;
}

void WebGPUImmediateDrawer::End() {
  if (context_) {
    // Later layers draw unscissored.
    context_->GetPass().SetScissorRect(0, 0, context_->GetRenderTargetWidth(),
                                       context_->GetRenderTargetHeight());
  }
  context_ = nullptr;
  OverlayDrawer::End();
}

}  // namespace rex::gpu::webgpu
