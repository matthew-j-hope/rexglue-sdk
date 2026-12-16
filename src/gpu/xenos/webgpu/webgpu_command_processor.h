/**
 * @file        gpu/xenos/webgpu/webgpu_command_processor.h
 * @brief       Command processor of the WebGPU driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include <rex/platform.h>

#include <rex/string/text.h>

#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/pipeline/shader/shader.h"
#include "gpu/xenos/pipeline/shader/spirv_translator.h"
#include "gpu/xenos/pipeline/shader/spirv_system_constants.h"
#include "gpu/xenos/webgpu/webgpu_shader.h"

namespace rex::gpu {
class Presenter;
class SPIRVShader;
}  // namespace rex::gpu

namespace rex::gpu::webgpu {

class WebGPUPipelineCache;
class WebGPUPrimitiveProcessor;
class WebGPURenderTargetCache;
class WebGPUProvider;
class WebGPUSharedMemory;
class WebGPUTextureCache;
class WebGPUUploadBufferPool;

/**
 * Runs PM4, fences, memory and register writes and interrupts like the null command processor,
 * and draws into host render targets with pipelines of the translated guest shaders.
 *
 * Textures are placeholders. Resolves write the shared memory on the GPU, and a swap untiles the
 * front buffer from there (or, for debugging, presents a render target). Commands are recorded into one encoder and submitted at swaps and before waits;
 * anything recorded outside a render pass ends the open render pass.
 */
class WebGPUCommandProcessor final : public CommandProcessor {
 public:
  WebGPUCommandProcessor(XenosGraphicsDriverBase* graphics_system, const TitleInfo& info,
                         IPhysicalMemory& memory, IPhysicalWriteWatch& watch,
                         IGuestInterrupts& interrupts);
  ~WebGPUCommandProcessor() override;

  void IssueSwap(u32 frontbuffer_ptr, u32 frontbuffer_width, u32 frontbuffer_height) override;
  void ClearCaches() override;
  void InvalidateGPUMemory() override;

  const WebGPUProvider& GetProvider() const { return *provider_; }
  /** Texture state (signs, swizzle) of the textures of the latest draw. */
  const WebGPUTextureCache& GetWebGPUTextureCache() const { return *texture_cache_; }
  WebGPUUploadBufferPool& GetUploadBufferPool() { return *upload_buffer_pool_; }
  /**
   * Returns the open command encoder for commands outside render passes, opening one if
   * needed. Ends the open render pass.
   */
  const wgpu::CommandEncoder& GetCommandEncoder();
  void EndRenderPass();
  /** Submits the recorded commands, if any. */
  void Submit();

  /**
   * Copies data for a uniform binding used by commands of the current submission; the data is
   * uploaded at the submit. The offset is aligned for uniform bindings.
   */
  bool AllocateTransientUniform(const void* data, u32 size, wgpu::Buffer& buffer_out,
                                u32& offset_out);
  /**
   * Like AllocateTransientUniform, for small compute constants that repeat between frames: the
   * same contents get the same slot of a persistent buffer, so bind groups made with it repeat
   * too (WebGPUProvider::CreateBindGroupCached). A new slot is written with Queue::WriteBuffer,
   * ordered before the next submit. Over 256 bytes, or when no slot is safe to reuse yet, this
   * is AllocateTransientUniform.
   */
  bool AllocateStableUniform(const void* data, u32 size, wgpu::Buffer& buffer_out,
                             u32& offset_out);
  WebGPUSharedMemory& GetSharedMemory() { return *shared_memory_; }

 protected:
  void WriteRegister(u32 index, u32 value) override;
  bool SetupContext() override;
  void ShutdownContext() override;
  Shader* LoadShader(xenos::ShaderType shader_type, u32 guest_address, const u32* host_address,
                     u32 dword_count) override;
  bool IssueDraw(xenos::PrimitiveType prim_type, u32 index_count, IndexBuffer* index_buffer_info,
                 bool major_mode_explicit) override;
  bool IssueCopy() override;
  void PrepareForWait() override;

 private:
  /** Makes the shared memory hold the vertex buffers the draw reads. */
  bool RequestVertexBuffers(const Shader& vertex_shader);

  const wgpu::CommandEncoder& EnsureCommandEncoder();
  /** Opens a render pass for the render targets of the last update, unless it is open. */
  bool EnsureRenderPass();
  /** Makes the fragment memexport buffer hold at least size_bytes plus a guard dword. */
  bool EnsureMemExportBuffer(u64 size_bytes);
  /**
   * Records copies of memexport destinations from the shared memory buffer to a readback buffer
   * (the title reads some results, such as Kinect depth, on the CPU). They reach guest memory in
   * FlushMemExportReadbacks, when the guest can next see GPU progress.
   */
  void ReadbackMemExport(const std::vector<draw_state::MemExportRange>& ranges);
  /** Waits for the recorded memexport readbacks and copies them to guest memory, in order. */
  /**
   * @param wait_all Wait for every pending readback; otherwise, with
   *        memexport_readback_deferred, deliver only those already done (in order), and wait only
   *        for those 2 or more swaps old.
   */
  void FlushMemExportReadbacks(bool wait_all = true);
  void MakeGpuWritesVisible() override;
  /** Runs the memexport of a vertex shader as a compute shader, one invocation per vertex. */
  void IssueVertexMemExport(const WebGPUShader& vertex_shader,
                            WebGPUShader::WebGPUTranslation& compute_translation,
                            SPIRVSystemConstantsInputs constants_inputs, u32 vertex_count,
                            const std::vector<draw_state::MemExportRange>& ranges);

  /**
   * Writes the constant buffers of a draw into the constant pages and returns their bind group
   * and dynamic offsets, ordered by binding.
   */
  bool UpdateConstants(const Shader& vertex_shader, const Shader* pixel_shader,
                       wgpu::BindGroup& bind_group_out,
                       u32 (&offsets_out)[SPIRVShaderTranslator::kConstantBufferCount]);
  void FlushConstantsBeforeSubmit();

  /** Uniform buffer the constants of one submission are written to, then uploaded at once. */
  struct ConstantPage {
    wgpu::Buffer buffer;
    wgpu::BindGroup bind_group;
    std::vector<u8> data;
    size_t used = 0;
  };
  ConstantPage* GetConstantPage(size_t index);
  static constexpr size_t kConstantPageSize = size_t(4) << 20;
  static constexpr u32 kFloatConstantsBindingSize = 256 * 4 * sizeof(f32);
  static constexpr u32 kBoolLoopConstantsBindingSize = (8 + 32) * sizeof(u32);
  static constexpr u32 kFetchConstantsBindingSize = 32 * 6 * sizeof(u32);

  /** The front buffer of a swap: the texture of fetch constant 0, from the texture cache. */
  struct FrontBuffer {
    wgpu::TextureView view;
    u32 width;
    u32 height;
    xenos::TextureFormat format;
    /** For the swap shader: host swizzle, 1 for the PWL gamma ramp (else the 256 entry table), padding. */
    std::array<u32, 4> constants;
  };
  /** @return False when the fetch constant is not a loadable 2D texture. */
  bool GetFrontBuffer(FrontBuffer& front_buffer_out);
  /**
   * Bind group of a shader's textures and samplers (placeholders where a texture is missing),
   * reused within the frame.
   */
  wgpu::BindGroup GetTextureBindGroup(const SPIRVShader* shader,
                                      const wgpu::BindGroupLayout& layout,
                                      const wgpu::BindGroup& placeholder_bind_group);
  /** With luma, alpha holds the luma of the result, for FXAA. */
  wgpu::RenderPipeline GetSwapPipeline(wgpu::TextureFormat format, bool luma);
  wgpu::RenderPipeline GetFXAAPipeline(wgpu::TextureFormat format, bool extreme);
  /** True when the swap draws through FXAA (gpu.xenos.swap_post_effect). */
  bool IsSwapFXAAEnabled() const;
  /**
   * Draws the front buffer into the guest output, through FXAA when enabled (the gamma ramp into
   * an intermediate texture with luma in alpha, then FXAA into the output), and submits.
   */
  bool DrawFrontBuffer(const FrontBuffer& front_buffer, const wgpu::Texture& output);
  /**
   * Browser output, with no presenter: draws the front buffer into an RGBA8 texture and reads it
   * back into wasm memory for the page (rex_webgpu_frame), which shows it on a canvas.
   */
  void ReadBackFrontBuffer(u32 frontbuffer_width, u32 frontbuffer_height);
  /**
   * Browser output, with no presenter: draws the front buffer into a WebGPU canvas
   * (OffscreenCanvas of this worker) and posts it to the page as an ImageBitmap
   * ({rexWebGPUFrame, sequence}). False if the canvas cannot be used (then read back instead).
   */
  bool PresentToWebCanvas(u32 frontbuffer_width, u32 frontbuffer_height);
#if REX_PLATFORM_EMSCRIPTEN
  wgpu::Surface web_surface_;
  u32 web_surface_width_ = 0;
  u32 web_surface_height_ = 0;
  u32 web_frame_sequence_ = 0;
  bool web_canvas_failed_ = false;
#endif
  wgpu::Texture readback_frame_texture_;
  wgpu::Buffer readback_frame_buffer_;
  /** Debugging: reads back the top left of a color render target, converted to RGBA8. */
  bool ReadRenderTargetRGBA8(const wgpu::Texture& texture, u32 width, u32 height,
                             std::vector<u32>& pixels_out);
  /** Debugging: reads back the top left 1280x720 of a render target and sums it up. */
  std::string DescribeRenderTarget(const wgpu::Texture& texture);
  /** Debugging: shows the color render target of the last resolve as the guest output. */
  void PresentRenderTarget(Presenter& presenter, u32 frontbuffer_width, u32 frontbuffer_height);

  const WebGPUProvider* provider_ = nullptr;
  std::unique_ptr<WebGPUUploadBufferPool> upload_buffer_pool_;
  std::unique_ptr<WebGPUSharedMemory> shared_memory_;
  std::unique_ptr<WebGPUPrimitiveProcessor> primitive_processor_;
  std::unique_ptr<WebGPUPipelineCache> pipeline_cache_;
  std::unique_ptr<WebGPURenderTargetCache> render_target_cache_;
  std::unique_ptr<WebGPUTextureCache> texture_cache_;
  u64 texture_submission_index_ = 0;
  /** Texture bind groups of the frame, by layout, views and samplers. */
  struct BindGroupKeyHasher {
    size_t operator()(const std::vector<uintptr_t>& key) const {
      size_t hash = 0xCBF29CE484222325ull;
      for (uintptr_t value : key) {
        hash = (hash ^ value) * 0x100000001B3ull;
      }
      return hash;
    }
  };
  std::unordered_map<std::vector<uintptr_t>, wgpu::BindGroup, BindGroupKeyHasher>
      texture_bind_groups_;
  std::vector<uintptr_t> texture_bind_group_key_;
  std::vector<wgpu::BindGroupEntry> texture_bind_group_entries_;
  wgpu::CommandEncoder command_encoder_;
  wgpu::RenderPassEncoder render_pass_;
  /** Attachments of the open render pass: depth, then color. */
  std::array<const void*, 1 + 4> render_pass_targets_{};
  wgpu::RenderPipeline render_pass_pipeline_;
  wgpu::BindGroup shared_memory_bind_group_;
  /** The shared memory writable, for vertex shaders with memexport run as compute shaders. */
  wgpu::BindGroup shared_memory_compute_bind_group_;
  /** Fragment memexport target, as large as the shared memory, created on first use. */
  wgpu::Buffer memexport_buffer_;
  u64 memexport_buffer_size_ = 0;
  wgpu::BindGroup shared_memory_memexport_bind_group_;

  SPIRVShaderTranslator::SystemConstants system_constants_;
  std::vector<std::unique_ptr<ConstantPage>> constant_pages_;
  size_t constant_page_current_ = 0;
  // AllocateStableUniform: two buffers used in turn. A full buffer is only reused after a
  // submit, so no recorded command still reads a slot that gets new contents.
  // 4096 slots each; a frame uses about 1500 different constants.
  static constexpr u32 kStableUniformBufferSize = 1 << 20;
  struct StableUniformBuffer {
    wgpu::Buffer buffer;
    std::vector<u8> data;
    std::unordered_multimap<u64, u32> slots;
    u32 used = 0;
    // submit_count_ when it was last written.
    u64 last_submit = 0;
  };
  std::array<StableUniformBuffer, 2> stable_uniforms_;
  u32 stable_uniform_current_ = 0;
  u64 submit_count_ = 0;
  /** Bytes last written for each constant buffer, to skip unchanged ones. */
  std::vector<u8> constants_last_[SPIRVShaderTranslator::kConstantBufferCount];
  u32 constants_offsets_[SPIRVShaderTranslator::kConstantBufferCount] = {};
  /** False until the constants are in the current page for this submission. */
  bool constants_valid_ = false;
  std::vector<u8> constants_scratch_;

  /** Color render target of the last resolve, for present_render_target. */
  wgpu::Texture last_resolve_texture_;
  std::vector<u32> present_pixels_;
  /** Resolves of the current frame: destination base and color source. */
  std::vector<std::pair<u32, wgpu::Texture>> frame_resolves_;
  /** For present_render_target 2: draws into each color target 0 of the current frame. */
  std::vector<std::pair<wgpu::Texture, u32>> frame_draw_targets_;
  u32 verify_shared_memory_interval_ = 0;
  u64 swap_count_ = 0;
  u64 draws_ready_ = 0;
  u64 draws_pipeline_failed_ = 0;
  u64 draws_pipeline_pending_ = 0;
  // Draws dropped because no colour or depth target is bound (nothing to draw to).
  u64 draws_no_target_ = 0;
  // Of those, draws whose pixel shader writes memory (memexport), which are lost.
  u64 draws_no_target_memexport_ = 0;
  u64 draws_shader_failed_ = 0;
  // Skipped while a shader module converts in the background (browser WGSL cache miss).
  u64 draws_shader_pending_ = 0;
  u64 draws_unsupported_ = 0;
  u64 draws_memexport_skipped_ = 0;
  u64 draws_memexport_pixel_skipped_ = 0;
  u64 draws_memexport_vertex_ = 0;
  u64 draws_memexport_pixel_ = 0;
  u64 memexport_readbacks_ = 0;
  u64 memexport_readback_flushes_ = 0;
  struct PendingMemExportReadback {
    wgpu::Buffer buffer;
    u64 size;
    std::vector<draw_state::MemExportRange> ranges;
    /** The map is requested when the copy is submitted, so it waits only for work up to it. */
    wgpu::Future map_future;
    /** 0 while mapping, 1 mapped, 2 failed; shared with the map callback. */
    std::shared_ptr<u8> map_status;
    /** swap_count_ when the export was drawn. */
    u64 swap;
  };
  std::vector<PendingMemExportReadback> pending_memexport_readbacks_;
  // Unmapped readback buffers for reuse (Dawn would zero-fill every new buffer).
  std::vector<wgpu::Buffer> free_memexport_readback_buffers_;

  // Command processor thread time per section, printed with the stats every 600 swaps.
  enum ProfileSection : u32 {
    kProfileDraw,
    kProfileTextures,
    kProfileRenderTargets,
    kProfileReadback,
    kProfileCopy,
    kProfileSubmit,
    kProfileSwap,
    kProfileCount,
  };
  // Off: no clock reads (each is a call out to JS in the browser).
  struct ProfileScope {
    ProfileScope(std::array<u64, kProfileCount>& totals, ProfileSection section)
        : totals_(totals), section_(section), enabled_(profile_enabled_) {
      if (enabled_) {
        start_ = std::chrono::steady_clock::now();
      }
    }
    ~ProfileScope() {
      if (enabled_) {
        totals_[section_] += u64(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - start_)
                                     .count());
      }
    }
    static inline bool profile_enabled_ = true;
    std::array<u64, kProfileCount>& totals_;
    ProfileSection section_;
    bool enabled_;
    std::chrono::steady_clock::time_point start_;
  };
  std::array<u64, kProfileCount> profile_us_{};
  std::chrono::steady_clock::time_point profile_start_ = std::chrono::steady_clock::now();
  wgpu::ShaderModule swap_shader_;
  // Keyed on the output format, and 1 for the luma variant.
  std::map<std::pair<wgpu::TextureFormat, bool>, wgpu::RenderPipeline> swap_pipelines_;
  wgpu::ShaderModule fxaa_shader_;
  // Keyed on the output format, and 1 for the extreme quality variant.
  std::map<std::pair<wgpu::TextureFormat, bool>, wgpu::RenderPipeline> fxaa_pipelines_;
  wgpu::Sampler fxaa_sampler_;
  wgpu::Texture fxaa_source_texture_;
};

}  // namespace rex::gpu::webgpu
