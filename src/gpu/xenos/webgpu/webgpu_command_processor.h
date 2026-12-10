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
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include <rex/string/text.h>

#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/pipeline/shader/shader.h"
#include "gpu/xenos/pipeline/shader/spirv_translator.h"

namespace rex::gpu {
class Presenter;
}  // namespace rex::gpu

namespace rex::gpu::webgpu {

class WebGPUPipelineCache;
class WebGPUPrimitiveProcessor;
class WebGPURenderTargetCache;
class WebGPUProvider;
class WebGPUSharedMemory;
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
  WebGPUSharedMemory& GetSharedMemory() { return *shared_memory_; }

 protected:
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

  /** The front buffer of a swap (the texture of fetch constant 0) in the shared memory. */
  struct FrontBuffer {
    u32 base;
    u32 size;
    u32 width;
    u32 height;
    /** For the swap shader: base in dwords, pitch, tiled, endian, swizzle, format, padding. */
    std::array<u32, 8> constants;
  };
  /** @return False when the fetch constant is not a 2D texture in a supported format. */
  bool GetFrontBuffer(FrontBuffer& front_buffer_out);
  wgpu::RenderPipeline GetSwapPipeline(wgpu::TextureFormat format);
  /** Untiles the front buffer from the shared memory into the guest output, and submits. */
  bool DrawFrontBuffer(const FrontBuffer& front_buffer, const wgpu::Texture& output);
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
  wgpu::CommandEncoder command_encoder_;
  wgpu::RenderPassEncoder render_pass_;
  /** Attachments of the open render pass: depth, then color. */
  std::array<const void*, 1 + 4> render_pass_targets_{};
  wgpu::RenderPipeline render_pass_pipeline_;
  wgpu::BindGroup shared_memory_bind_group_;

  SPIRVShaderTranslator::SystemConstants system_constants_;
  std::vector<std::unique_ptr<ConstantPage>> constant_pages_;
  size_t constant_page_current_ = 0;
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
  u64 draws_shader_failed_ = 0;
  u64 draws_unsupported_ = 0;
  u64 draws_memexport_skipped_ = 0;
  wgpu::ShaderModule swap_shader_;
  wgpu::RenderPipeline swap_pipeline_;
  wgpu::TextureFormat swap_pipeline_format_ = wgpu::TextureFormat::Undefined;
};

}  // namespace rex::gpu::webgpu
