/**
 * @file        gpu/xenos/host/webgpu/webgpu_upload_buffer_pool.h
 * @brief       Staging memory for copies into GPU buffers and textures, in command order
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <vector>

#include <webgpu/webgpu_cpp.h>

#include <rex/types.h>

namespace rex::gpu::webgpu {

class WebGPUProvider;

/**
 * Hands out CPU-written staging memory that commands copy from (CopyBufferToBuffer,
 * CopyBufferToTexture). Unlike Queue::WriteBuffer, such copies happen in the order they are
 * recorded, between the draws around them.
 *
 * Pages are host memory with a buffer each; FlushBeforeSubmit writes the bytes used since the
 * last flush to the buffers (Queue::WriteBuffer, ordered before the next submit), and must run
 * before the commands that read them are submitted. The pages are then reused: a later write
 * to a buffer is ordered after the submits before it. Only the used bytes cross to the GPU
 * (with emdawnwebgpu, unmapping a buffer created mapped copies all of it). One thread only.
 */
class WebGPUUploadBufferPool {
 public:
  explicit WebGPUUploadBufferPool(const WebGPUProvider& provider, u64 page_size = 4 << 20);
  ~WebGPUUploadBufferPool();

  /**
   * Reserves staging memory, possibly less than asked for when a page fills up.
   *
   * @param size Bytes wanted.
   * @param alignment Alignment of the offset, a power of two, at most 256.
   * @param minimum Fewest bytes to return; a multiple of alignment, at most the page size.
   * @param buffer_out Receives the staging buffer.
   * @param offset_out Receives the offset in it.
   * @param size_out Receives the bytes reserved, at least minimum and at most size.
   * @return The CPU address of the reserved bytes, or null when a page cannot be created.
   */
  u8* Request(u64 size, u64 alignment, u64 minimum, wgpu::Buffer& buffer_out, u64& offset_out,
              u64& size_out);

  /** Writes the pages used since the last flush, before a submit that reads them. */
  void FlushBeforeSubmit();

 private:
  struct Page {
    wgpu::Buffer buffer;
    std::vector<u8> data;
    u64 used = 0;
  };

  const WebGPUProvider& provider_;
  u64 page_size_;
  /** Pages in use since the last flush; the last one is being filled. */
  std::vector<Page> pages_;
  /** Flushed pages of page_size_, for reuse. */
  std::vector<Page> free_pages_;
};

}  // namespace rex::gpu::webgpu
