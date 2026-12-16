/**
 * @file        gpu/xenos/webgpu/webgpu_render_target_cache.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/pipeline/texture/cache.h"
#include "gpu/xenos/pipeline/render_target/cache.h"
#include "gpu/xenos/webgpu/webgpu_spirv_util.h"

namespace rex::gpu::webgpu {

class WebGPUCommandProcessor;
class WebGPUSharedMemory;

/**
 * Host render targets on the shared EDRAM ownership tracking. Each render target is a texture
 * as wide as its EDRAM pitch.
 *
 * Resolves dump the render targets into an EDRAM buffer with WGSL compute shaders, then run the
 * prebuilt resolve copy shaders (their push constants patched into a uniform buffer) into the
 * shared memory.
 *
 * Not done yet: ownership transfers (a render target taking over EDRAM written through another
 * one starts from its own old contents) and the pixel shader interlock path.
 */
class WebGPURenderTargetCache final : public RenderTargetCache {
 public:
  /** What a render pipeline must match in the render pass. */
  struct RenderPassKey {
    /** Bit 0 for depth, 1 + i for color target i. */
    u32 depth_and_color_used = 0;
    u32 sample_count = 1;
    wgpu::TextureFormat depth_format = wgpu::TextureFormat::Undefined;
    std::array<wgpu::TextureFormat, xenos::kMaxColorRenderTargets> color_formats{};
    bool operator==(const RenderPassKey&) const = default;
  };

  class WebGPURenderTarget final : public RenderTarget {
   public:
    WebGPURenderTarget(RenderTargetKey key, wgpu::Texture texture, wgpu::TextureView view)
        : RenderTarget(key), texture_(std::move(texture)), view_(std::move(view)) {}
    const wgpu::Texture& GetTexture() const { return texture_; }
    const wgpu::TextureView& GetView() const { return view_; }
    /** Color, or the depth aspect of depth, for shader reads. */
    const wgpu::TextureView& GetSampleView();
    /** The stencil aspect of a depth target, for shader reads. */
    const wgpu::TextureView& GetStencilSampleView();

   private:
    wgpu::Texture texture_;
    wgpu::TextureView view_;
    wgpu::TextureView sample_view_;
    wgpu::TextureView stencil_sample_view_;
  };

  WebGPURenderTargetCache(WebGPUCommandProcessor& command_processor,
                          const xenos::RegisterFile& register_file, const XenosSettings& settings,
                          IPhysicalMemory& memory);
  ~WebGPURenderTargetCache() override;

  bool Initialize();
  void Shutdown();

  Path GetPath() const override { return Path::kHostRenderTargets; }

  bool Update(bool is_rasterization_done, xenos::reg::RB_DEPTHCONTROL normalized_depth_control,
              u32 normalized_color_mask, const Shader& vertex_shader) override;

  /** Render targets of the last Update: depth first, then the color targets. */
  const std::array<WebGPURenderTarget*, 1 + xenos::kMaxColorRenderTargets>&
  GetLastUpdateRenderTargets() const {
    return last_update_render_targets_;
  }
  const RenderPassKey& GetLastUpdateRenderPassKey() const { return last_update_render_pass_key_; }

  /**
   * Copies the resolve source into the shared memory, then clears the source if requested. Ends
   * the open render pass.
   *
   * @param written_address_out, written_length_out The range of guest memory written.
   */
  bool Resolve(WebGPUSharedMemory& shared_memory, TextureCache& texture_cache,
               u32& written_address_out,
               u32& written_length_out);
  u64 GetResolveCopyCount() const { return resolve_copy_count_; }
  u64 GetResolveCopySkippedCount() const { return resolve_copy_skipped_count_; }
  /** Clears requested by resolves, and those skipped (formats without blending, partially). */
  u64 GetClearCount() const { return clear_count_; }
  u64 GetClearSkippedCount() const { return clear_skipped_count_; }
  /** Ownership transfers between render targets aliasing EDRAM, and those skipped (depth). */
  u64 GetTransferCount() const { return transfer_count_; }
  u64 GetTransferSkippedCount() const { return transfer_skipped_count_; }

  wgpu::TextureFormat GetColorFormat(xenos::ColorRenderTargetFormat format) const;
  wgpu::TextureFormat GetDepthFormat(xenos::DepthRenderTargetFormat format) const;
  /** The host has no 2x MSAA, so 2x render targets have 4 samples. */
  static u32 GetSampleCount(xenos::MSAASamples msaa_samples) {
    return msaa_samples == xenos::MSAASamples::k1X ? 1 : 4;
  }

 protected:
  // With linear storage (RGBA16Unorm), 8_8_8_8_GAMMA needs its own host targets.
  bool IsGammaFormatHostStorageSeparate() const override { return gamma_as_unorm16_; }
  u32 GetMaxRenderTargetWidth() const override;
  u32 GetMaxRenderTargetHeight() const override;
  std::unique_ptr<RenderTarget> CreateRenderTarget(RenderTargetKey key) override;
  bool IsHostDepthEncodingDifferent(xenos::DepthRenderTargetFormat) const override {
    return false;
  }

 private:
  void ResolveClear(const draw_state::ResolveRequest& resolve_info);
  /** Writes the render targets covering an EDRAM range into the EDRAM buffer. */
  bool DumpRenderTargets(u32 dump_base, u32 dump_row_length_used, u32 dump_rows, u32 dump_pitch,
                         wgpu::ComputePassEncoder* shared_pass = nullptr);
  /**
   * Writes the given rectangles of render targets into the EDRAM buffer. With shared_pass the
   * dispatches go into that compute pass (begun if null), which the caller ends.
   */
  bool DumpRectangles(const ResolveCopyDumpRectangle* rectangles, size_t rectangle_count,
                      u32 dump_base, u32 dump_row_length_used, u32 dump_pitch,
                      wgpu::ComputePassEncoder* shared_pass = nullptr);
  /**
   * Copies the EDRAM contents of the transfer sources into a render target taking ownership of
   * their range, through the EDRAM buffer: the sources are dumped as the guest layout, then a
   * draw unpacks it in the destination's format, as aliasing EDRAM behaves on the guest. WebGPU
   * shaders cannot write stencil, so depth destinations take one draw for depth (stencil set to
   * 0) and one per stencil bit (that bit's write mask, discarding where the bit is 0).
   */
  void PerformTransfers(WebGPURenderTarget& dest, const std::vector<Transfer>& transfers,
                        const Transfer::Rectangle* cutout = nullptr);
  wgpu::RenderPipeline GetTransferLoadPipeline(const RenderTargetKey& key);
  /** Index 0 writes depth and zero stencil, 1 + i sets stencil bit i. */
  const std::array<wgpu::RenderPipeline, 9>* GetTransferDepthPipelines(const RenderTargetKey& key);
  wgpu::ShaderModule CreateTransferShader(const RenderTargetKey& key, const std::string& label);
  wgpu::ComputePipeline GetDumpPipeline(const RenderTargetKey& key);
  wgpu::ComputePipeline GetResolveCopyPipeline(draw_state::ResolveCopyShaderIndex index);
  /** Clears a rectangle of a render target with a draw; the value comes from fixed state. */
  void ClearRectangle(WebGPURenderTarget& render_target, const Transfer::Rectangle& rectangle,
                      u64 guest_clear_value);
  wgpu::RenderPipeline GetClearPipeline(wgpu::TextureFormat format, u32 sample_count,
                                        bool is_depth);

  WebGPUCommandProcessor& command_processor_;
  IPhysicalMemory& memory_;
  bool depth_float32_supported_ = false;
  /**
   * Renderable 16-bit snorm (texture-formats-tier1). Without it, 16-bit fixed-point targets are
   * float16, which neither clamps to -32...32 nor turns NaN into 0 as the guest does.
   */
  bool snorm16_supported_ = false;
  // 8_8_8_8_GAMMA stored as linear in RGBA16Unorm (blending in linear space, as on the guest),
  // converted to and from PWL gamma at the EDRAM. Otherwise RGBA8 holding gamma, encoded by the
  // pixel shader, which blends in gamma space.
  bool gamma_as_unorm16_ = false;

 public:
  bool IsGammaRenderTargetAsUnorm16() const { return gamma_as_unorm16_; }

 private:
  wgpu::ShaderModule clear_shader_;
  wgpu::PipelineLayout clear_pipeline_layout_;
  std::map<std::pair<u32, u32>, wgpu::RenderPipeline> clear_pipelines_;
  std::vector<Transfer> clear_transfers_[2];
  wgpu::Buffer edram_buffer_;
  /** Keyed on the resource format, sample count and depth bit. */
  std::map<u32, wgpu::ComputePipeline> dump_pipelines_;
  std::array<wgpu::ComputePipeline, size_t(draw_state::ResolveCopyShaderIndex::kCount)>
      resolve_copy_pipelines_{};
  std::array<bool, size_t(draw_state::ResolveCopyShaderIndex::kCount)>
      resolve_copy_pipeline_failed_{};
  // Started by Initialize, taken by GetResolveCopyPipeline.
  std::array<PendingComputePipeline, size_t(draw_state::ResolveCopyShaderIndex::kCount)>
      resolve_copy_pipelines_pending_{};
  std::vector<ResolveCopyDumpRectangle> dump_rectangles_;
  // The transfers of a PerformTransfers call whose sources were dumped.
  std::vector<const Transfer*> transfers_dumped_;
  // Bit per guest MSAA mode (1x, 2x, 4x) whose first render target was logged.
  u32 msaa_modes_logged_ = 0;
  /** Keyed on the resource format and sample count. */
  wgpu::BindGroupLayout transfer_bind_group_layout_;
  wgpu::PipelineLayout transfer_pipeline_layout_;
  std::map<u32, wgpu::RenderPipeline> transfer_load_pipelines_;
  /** Keyed on the depth format and sample count; empty when creation failed. */
  std::map<u32, std::array<wgpu::RenderPipeline, 9>> transfer_depth_pipelines_;
  u64 transfer_count_ = 0;
  u64 transfer_skipped_count_ = 0;
  u64 resolve_copy_count_ = 0;
  u64 resolve_copy_skipped_count_ = 0;
  u64 clear_count_ = 0;
  u64 clear_skipped_count_ = 0;
  std::array<WebGPURenderTarget*, 1 + xenos::kMaxColorRenderTargets>
      last_update_render_targets_{};
  RenderPassKey last_update_render_pass_key_;
};

}  // namespace rex::gpu::webgpu
