/**
 * @file        gpu/xenos/host/webgpu/webgpu_immediate_drawer.h
 * @brief       Draws the UI overlays with WebGPU
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <memory>

#include <webgpu/webgpu_cpp.h>

#include "gpu/xenos/host/immediate_drawer.h"

namespace rex::gpu::webgpu {

class WebGPUProvider;
class WebGPUOverlayDrawContext;

class WebGPUImmediateDrawer final : public OverlayDrawer {
  struct Key {};

 public:
  WebGPUImmediateDrawer(Key, const WebGPUProvider& provider) : provider_(provider) {}
  ~WebGPUImmediateDrawer() override;

  static std::unique_ptr<WebGPUImmediateDrawer> Create(const WebGPUProvider& provider);

  [[nodiscard]] Result<std::unique_ptr<OverlayTexture>> CreateTexture(
      u32 width, u32 height, OverlayTextureFilter filter, bool repeat,
      std::span<const u8> rgba8) override;

  void Begin(OverlayDrawContext& context, f32 width, f32 height) override;
  void BeginBatch(const OverlayBatch& batch) override;
  void Draw(const OverlayDraw& draw) override;
  void EndBatch() override;
  void End() override;

 private:
  class WebGPUOverlayTexture;

  bool Initialize();
  wgpu::RenderPipeline GetPipeline(wgpu::TextureFormat format, OverlayPrimitive primitive);
  /** Reserves bytes in the per-paint buffer, growing it, and returns the offset. */
  u64 Allocate(u64 size, u64 alignment);

  const WebGPUProvider& provider_;

  wgpu::ShaderModule module_;
  wgpu::BindGroupLayout constants_layout_;
  wgpu::BindGroupLayout texture_layout_;
  wgpu::PipelineLayout pipeline_layout_;
  // [linear][repeat]
  std::array<std::array<wgpu::Sampler, 2>, 2> samplers_;
  std::unique_ptr<OverlayTexture> white_texture_;

  wgpu::TextureFormat pipeline_format_ = wgpu::TextureFormat::Undefined;
  std::array<wgpu::RenderPipeline, 2> pipelines_;

  // Geometry and constants of one paint. A new paint reuses the buffer from the start: the queue
  // runs writes after the commands submitted before them.
  wgpu::Buffer buffer_;
  wgpu::BindGroup constants_bind_group_;
  u64 buffer_used_ = 0;
  u64 paint_index_ = UINT64_MAX;

  // Between Begin and End.
  WebGPUOverlayDrawContext* context_ = nullptr;
  bool batch_open_ = false;
  bool batch_has_indices_ = false;
};

}  // namespace rex::gpu::webgpu
