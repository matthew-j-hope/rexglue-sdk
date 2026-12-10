/**
 * @file        gpu/xenos/webgpu/webgpu_primitive_processor.h
 * @brief       Index buffers of the shared primitive processor on WebGPU
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <utility>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include "gpu/xenos/primitive_processor.h"

namespace rex::gpu::webgpu {

class WebGPUCommandProcessor;

/**
 * WebGPU has no geometry shaders, triangle fans or line loops: quads become triangle lists and
 * point sprites and rectangles are expanded in the vertex shader, as on Vulkan without geometry
 * shaders.
 *
 * Converted indices live for a frame in arena buffers. They are written with Queue::WriteBuffer
 * before each submit: no region is written twice, so running before the submit's commands is
 * harmless (mapped buffers can only be copy sources in WebGPU, so they cannot be index buffers).
 */
class WebGPUPrimitiveProcessor final : public PrimitiveProcessor {
 public:
  WebGPUPrimitiveProcessor(const xenos::RegisterFile& register_file, const XenosSettings& settings,
                           IPhysicalMemory& memory, IPhysicalWriteWatch& watch,
                           SharedMemory& shared_memory, WebGPUCommandProcessor& command_processor)
      : PrimitiveProcessor(register_file, settings, memory, watch, shared_memory),
        command_processor_(command_processor) {}
  ~WebGPUPrimitiveProcessor() override;

  bool Initialize();
  void Shutdown();

  /** Writes the converted indices of this frame not written yet. Before every submit. */
  void FlushBeforeSubmit();
  /** Drops the frame's converted indices, after the frame's last submit. */
  void EndFrame();

  std::pair<const wgpu::Buffer*, u64> GetBuiltinIndexBuffer(size_t handle) const {
    return {&builtin_index_buffer_, GetBuiltinIndexBufferOffsetBytes(handle)};
  }
  std::pair<const wgpu::Buffer*, u64> GetConvertedIndexBuffer(size_t handle) const {
    const ConvertedIndices& indices = converted_[handle];
    return {&arenas_[indices.arena].buffer, indices.offset};
  }

 protected:
  bool InitializeBuiltinIndexBuffer(size_t size_bytes,
                                    std::function<void(void*)> fill_callback) override;
  void* RequestHostConvertedIndexBufferForCurrentFrame(xenos::IndexFormat format, u32 index_count,
                                                       bool coalign_for_simd,
                                                       u32 coalignment_original_address,
                                                       size_t& driver_handle_out) override;

 private:
  struct Arena {
    wgpu::Buffer buffer;
    std::vector<u8> data;
    u64 used = 0;
    u64 flushed = 0;
  };
  struct ConvertedIndices {
    size_t arena;
    u64 offset;
  };

  WebGPUCommandProcessor& command_processor_;
  wgpu::Buffer builtin_index_buffer_;
  std::vector<Arena> arenas_;
  std::vector<ConvertedIndices> converted_;
};

}  // namespace rex::gpu::webgpu
