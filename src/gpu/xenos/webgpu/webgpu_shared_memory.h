/**
 * @file        gpu/xenos/webgpu/webgpu_shared_memory.h
 * @brief       Guest physical memory mirrored in one WebGPU storage buffer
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

#include "gpu/xenos/shared_memory.h"

namespace rex::gpu::webgpu {

class WebGPUCommandProcessor;

/**
 * The 512 MB of guest physical memory as one buffer (storage, index, vertex, copy). Pages are
 * uploaded when a draw requests them, by copies recorded in the command processor's encoder, so
 * each draw sees the memory as it was when the draw was issued. WebGPU orders the accesses
 * itself; there are no barriers.
 */
class WebGPUSharedMemory final : public SharedMemory {
 public:
  WebGPUSharedMemory(WebGPUCommandProcessor& command_processor, IPhysicalMemory& memory,
                     IPhysicalWriteWatch& watch);
  ~WebGPUSharedMemory() override;

  bool Initialize();
  void Shutdown();

  const wgpu::Buffer& GetBuffer() const { return buffer_; }

  /** Remembers the uploaded pages for VerifyValidPages. */
  void SetRecordUploads(bool record) { record_uploads_ = record; }

  /**
   * Compares the uploaded pages that are still valid with guest memory, reading the buffer back.
   * Waits for the GPU. Debugging only.
   *
   * @return The number of mismatching pages, or -1 when the read-back failed.
   */
  i64 VerifyValidPages();

 protected:
  bool UploadRanges(const std::vector<std::pair<u32, u32>>& upload_page_ranges) override;

 private:
  WebGPUCommandProcessor& command_processor_;
  wgpu::Buffer buffer_;
  /** Page ranges uploaded since the last verification, for VerifyValidPages. */
  std::vector<std::pair<u32, u32>> uploaded_page_ranges_;
  bool record_uploads_ = false;
};

}  // namespace rex::gpu::webgpu
