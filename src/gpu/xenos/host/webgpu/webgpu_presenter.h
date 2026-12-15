/**
 * @file        gpu/xenos/host/webgpu/webgpu_presenter.h
 * @brief       Presents the guest output and the overlays through a WebGPU surface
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

#include "gpu/xenos/host/presenter.h"

namespace rex::gpu::webgpu {

class WebGPUProvider;

/** Draw state an overlay drawer records into: the open render pass of the paint. */
class WebGPUOverlayDrawContext final : public gpu::OverlayDrawContext {
 public:
  WebGPUOverlayDrawContext(gpu::IPresenter& presenter, u32 render_target_width,
                           u32 render_target_height, const wgpu::RenderPassEncoder& pass,
                           wgpu::TextureFormat format, u64 paint_index)
      : gpu::OverlayDrawContext(&presenter, render_target_width, render_target_height),
        pass_(pass),
        format_(format),
        paint_index_(paint_index) {}

  const wgpu::RenderPassEncoder& GetPass() const { return pass_; }
  wgpu::TextureFormat GetFormat() const { return format_; }
  /** Increases with every paint, so a drawer can recycle its per-paint memory. */
  u64 GetPaintIndex() const { return paint_index_; }

 private:
  const wgpu::RenderPassEncoder& pass_;
  wgpu::TextureFormat format_;
  u64 paint_index_;
};

class WebGPUPresenter final : public Presenter {
  struct Key {};

 public:
  /** The guest output texture format. */
  // 10 bits per channel, as the Vulkan and D3D12 presenters: the PWL gamma ramp and FXAA give more
  // than 8 bits, which the dither paint effect then keeps from banding.
  static constexpr wgpu::TextureFormat kGuestOutputFormat = wgpu::TextureFormat::RGB10A2Unorm;

  /**
   * Hands the refresher the guest output texture of one mailbox slot. The texture can be a copy
   * destination, a render attachment and a copy source. Commands writing it must be submitted to
   * the provider's queue before the refresher returns.
   */
  class WebGPUGuestOutputRefreshContext final : public GuestOutputRefreshContext {
   public:
    WebGPUGuestOutputRefreshContext(bool& is_8bpc_out, const wgpu::Texture& texture)
        : GuestOutputRefreshContext(is_8bpc_out), texture_(texture) {}

    const wgpu::Texture& GetTexture() const { return texture_; }

   private:
    const wgpu::Texture& texture_;
  };

  WebGPUPresenter(Key, HostGPULossCallback host_gpu_loss_callback,
                  const XenosGraphicsDriverBase& driver, const WebGPUProvider& provider)
      : Presenter(std::move(host_gpu_loss_callback), driver), provider_(provider) {}
  ~WebGPUPresenter() override;

  static std::unique_ptr<WebGPUPresenter> Create(HostGPULossCallback host_gpu_loss_callback,
                                                 const XenosGraphicsDriverBase& driver,
                                                 const WebGPUProvider& provider);

  gpu::Surface::TypeFlags GetSupportedSurfaceTypes() const override;

  const WebGPUProvider& GetProvider() const { return provider_; }

 protected:
  SurfacePaintConnectResult ConnectOrReconnectPaintingToSurfaceFromUIThread(
      gpu::Surface& new_surface, u32 new_surface_width, u32 new_surface_height, bool was_paintable,
      bool& is_vsync_implicit_out) override;
  void DriverDisconnectPaintingFromSurface() override;
  bool DriverRefreshGuestOutput(
      u32 mailbox_index, u32 frontbuffer_width, u32 frontbuffer_height,
      rex::MoveOnlyFunction<bool(GuestOutputRefreshContext& context)> refresher,
      bool& is_8bpc_out) override;
  PaintResult DriverPaintAndPresent(bool execute_ui_drawers) override;

 private:
  struct GuestOutputTexture {
    wgpu::Texture texture;
    u32 width = 0;
    u32 height = 0;
  };

  bool InitializeSurfaceIndependent();
  wgpu::RenderPipeline GetGuestOutputPipeline(wgpu::TextureFormat format, bool dither);
  void CaptureFrame(const wgpu::Texture& texture, u32 width, u32 height,
                    wgpu::CommandEncoder& encoder, wgpu::Buffer& buffer_out, u32& row_pitch_out);

  const WebGPUProvider& provider_;

  std::array<GuestOutputTexture, kGuestOutputMailboxSize> guest_output_textures_;

  wgpu::ShaderModule guest_output_module_;
  wgpu::BindGroupLayout guest_output_bind_group_layout_;
  wgpu::PipelineLayout guest_output_pipeline_layout_;
  wgpu::Sampler guest_output_sampler_;
  wgpu::Buffer guest_output_constants_;
  // Bilinear, then bilinear with dither.
  std::array<wgpu::RenderPipeline, 2> guest_output_pipelines_;
  std::array<wgpu::TextureFormat, 2> guest_output_pipeline_formats_{
      wgpu::TextureFormat::Undefined, wgpu::TextureFormat::Undefined};

  // Paint connection, UI thread.
  gpu::Surface* connected_surface_ = nullptr;
  wgpu::Surface surface_;
  wgpu::TextureFormat surface_format_ = wgpu::TextureFormat::Undefined;
  wgpu::TextureUsage surface_usage_ = wgpu::TextureUsage::None;
  wgpu::PresentMode surface_present_mode_ = wgpu::PresentMode::Undefined;
  u32 surface_width_ = 0;
  u32 surface_height_ = 0;
  u64 paint_index_ = 0;
};

}  // namespace rex::gpu::webgpu
