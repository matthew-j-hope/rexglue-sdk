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

#include <memory>
#include <unordered_map>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include <rex/string/text.h>

#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/pipeline/shader/shader.h"

namespace rex::gpu::webgpu {

class WebGPUPipelineCache;
class WebGPUPrimitiveProcessor;
class WebGPUProvider;
class WebGPUSharedMemory;
class WebGPUUploadBufferPool;

/**
 * Runs PM4, fences, memory and register writes and interrupts like the null command processor.
 *
 * Draws are processed up to shader translation (primitive processing, index and vertex buffer
 * uploads, translated shader modules); nothing is rasterized yet. Copies are skipped, and a swap presents the front buffer texture read
 * from guest memory and untiled on the CPU. Pipelines, render targets, resolves and textures
 * replace this step by step.
 *
 * Commands are recorded into one encoder and submitted at swaps and before waits.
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
  /** Returns the open command encoder, opening one if needed. */
  const wgpu::CommandEncoder& GetCommandEncoder();
  /** Submits the recorded commands, if any. */
  void Submit();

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

  /**
   * Reads the 2D texture of fetch constant 0, the front buffer of a swap, as RGBA8.
   *
   * @return False when the fetch constant is not a 2D texture in a supported format.
   */
  bool ReadFrontBuffer(u32& width_out, u32& height_out);

  const WebGPUProvider* provider_ = nullptr;
  std::unique_ptr<WebGPUUploadBufferPool> upload_buffer_pool_;
  std::unique_ptr<WebGPUSharedMemory> shared_memory_;
  std::unique_ptr<WebGPUPrimitiveProcessor> primitive_processor_;
  std::unique_ptr<WebGPUPipelineCache> pipeline_cache_;
  wgpu::CommandEncoder command_encoder_;
  u32 verify_shared_memory_interval_ = 0;
  u64 swap_count_ = 0;
  u64 draws_ready_ = 0;
  u64 draws_shader_failed_ = 0;
  u64 draws_unsupported_ = 0;
  u64 draws_memexport_skipped_ = 0;
  std::vector<u32> front_buffer_rgba8_;
};

}  // namespace rex::gpu::webgpu
