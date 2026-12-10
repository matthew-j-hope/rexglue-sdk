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

#include "gpu/xenos/command_processor.h"
#include "gpu/xenos/pipeline/shader/shader.h"

namespace rex::gpu::webgpu {

class WebGPUProvider;

/**
 * Runs PM4, fences, memory and register writes and interrupts like the null command processor.
 *
 * First light: draws and copies are skipped, and a swap presents the front buffer texture read
 * from guest memory and untiled on the CPU. The draw path (shared memory, pipelines, render
 * targets, resolves, textures) replaces this step by step.
 */
class WebGPUCommandProcessor final : public CommandProcessor {
 public:
  WebGPUCommandProcessor(XenosGraphicsDriverBase* graphics_system, const TitleInfo& info,
                         IPhysicalMemory& memory, IPhysicalWriteWatch& watch,
                         IGuestInterrupts& interrupts);
  ~WebGPUCommandProcessor() override;

  void IssueSwap(u32 frontbuffer_ptr, u32 frontbuffer_width, u32 frontbuffer_height) override;

 protected:
  bool SetupContext() override;
  void ShutdownContext() override;
  Shader* LoadShader(xenos::ShaderType shader_type, u32 guest_address, const u32* host_address,
                     u32 dword_count) override;
  bool IssueDraw(xenos::PrimitiveType prim_type, u32 index_count, IndexBuffer* index_buffer_info,
                 bool major_mode_explicit) override;
  bool IssueCopy() override;

 private:
  /**
   * Reads the 2D texture of fetch constant 0, the front buffer of a swap, as RGBA8.
   *
   * @return False when the fetch constant is not a 2D texture in a supported format.
   */
  bool ReadFrontBuffer(u32& width_out, u32& height_out);

  const WebGPUProvider* provider_ = nullptr;
  std::unordered_map<u64, std::unique_ptr<Shader>> shaders_;
  std::vector<u32> front_buffer_rgba8_;
};

}  // namespace rex::gpu::webgpu
