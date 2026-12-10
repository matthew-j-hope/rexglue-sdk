/**
 * @file        gpu/xenos/webgpu/webgpu_shared_memory.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_shared_memory.h"

#include <algorithm>
#include <cstring>

#include <rex/logging/log_category.h>

#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/host/webgpu/webgpu_upload_buffer_pool.h"
#include "gpu/xenos/physical_memory.h"
#include "gpu/xenos/webgpu/webgpu_command_processor.h"

namespace rex::gpu::webgpu {

WebGPUSharedMemory::WebGPUSharedMemory(WebGPUCommandProcessor& command_processor,
                                       IPhysicalMemory& memory, IPhysicalWriteWatch& watch)
    : SharedMemory(memory, watch), command_processor_(command_processor) {}

WebGPUSharedMemory::~WebGPUSharedMemory() {
  Shutdown();
}

bool WebGPUSharedMemory::Initialize() {
  const WebGPUProvider& provider = command_processor_.GetProvider();
  const wgpu::Limits& limits = provider.GetLimits();
  if (limits.maxBufferSize < kBufferSize || limits.maxStorageBufferBindingSize < kBufferSize) {
    REXGPU_ERROR(
        "WebGPU shared memory: the device allows buffers of {} MB and storage bindings of {} MB, "
        "{} MB are needed",
        limits.maxBufferSize >> 20, limits.maxStorageBufferBindingSize >> 20, kBufferSize >> 20);
    return false;
  }
  wgpu::BufferDescriptor descriptor{};
  descriptor.label = "shared memory";
  descriptor.size = kBufferSize;
  descriptor.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Index |
                     wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopySrc |
                     wgpu::BufferUsage::CopyDst;
  buffer_ = provider.GetDevice().CreateBuffer(&descriptor);
  if (!buffer_) {
    REXGPU_ERROR("WebGPU shared memory: failed to create the {} MB buffer", kBufferSize >> 20);
    return false;
  }
  InitializeCommon();
  return true;
}

void WebGPUSharedMemory::Shutdown() {
  if (!buffer_) {
    return;
  }
  ShutdownCommon();
  buffer_.Destroy();
  buffer_ = nullptr;
}

bool WebGPUSharedMemory::UploadRanges(const std::vector<std::pair<u32, u32>>& upload_page_ranges) {
  if (upload_page_ranges.empty()) {
    return true;
  }
  const u32 page_size_log2 = GetPageSizeLog2();
  const u64 page_size = u64(1) << page_size_log2;
  WebGPUUploadBufferPool& upload_pool = command_processor_.GetUploadBufferPool();
  const wgpu::CommandEncoder& encoder = command_processor_.GetCommandEncoder();
  for (auto [page_first, page_count] : upload_page_ranges) {
    if (record_uploads_) {
      uploaded_page_ranges_.emplace_back(page_first, page_count);
    }
    while (page_count) {
      wgpu::Buffer upload_buffer;
      u64 upload_offset, upload_size;
      u8* mapping = upload_pool.Request(u64(page_count) << page_size_log2, page_size, page_size,
                                        upload_buffer, upload_offset, upload_size);
      if (!mapping) {
        return false;
      }
      const u32 start = page_first << page_size_log2;
      const u8* source = GetPhysicalForRead(GetMemory(), start, static_cast<u32>(upload_size));
      if (!source) {
        return false;
      }
      MarkRangeValid(start, static_cast<u32>(upload_size), false);
      std::memcpy(mapping, source, upload_size);
      encoder.CopyBufferToBuffer(upload_buffer, upload_offset, buffer_, start, upload_size);
      const u32 pages = static_cast<u32>(upload_size >> page_size_log2);
      page_first += pages;
      page_count -= pages;
    }
  }
  return true;
}

i64 WebGPUSharedMemory::VerifyValidPages() {
  const u32 page_size_log2 = GetPageSizeLog2();
  std::vector<std::pair<u32, u32>> ranges;
  ranges.swap(uploaded_page_ranges_);
  if (ranges.empty()) {
    return 0;
  }
  std::sort(ranges.begin(), ranges.end());
  // Merge, and cap the read-back at 64 MB.
  std::vector<std::pair<u32, u32>> merged;
  u64 total_pages = 0;
  const u64 max_pages = (u64(64) << 20) >> page_size_log2;
  for (auto [first, count] : ranges) {
    if (!merged.empty() && first <= merged.back().first + merged.back().second) {
      const u32 end = std::max(merged.back().first + merged.back().second, first + count);
      total_pages += end - (merged.back().first + merged.back().second);
      merged.back().second = end - merged.back().first;
    } else {
      merged.emplace_back(first, count);
      total_pages += count;
    }
  }
  total_pages = 0;
  for (size_t i = 0; i < merged.size(); ++i) {
    if (total_pages + merged[i].second >= max_pages) {
      merged[i].second = static_cast<u32>(max_pages - total_pages);
      merged.resize(i + 1);
    }
    total_pages += merged[i].second;
  }

  const WebGPUProvider& provider = command_processor_.GetProvider();
  command_processor_.Submit();
  wgpu::BufferDescriptor descriptor{};
  descriptor.label = "shared memory verification";
  descriptor.size = total_pages << page_size_log2;
  descriptor.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
  wgpu::Buffer readback = provider.GetDevice().CreateBuffer(&descriptor);
  wgpu::CommandEncoder encoder = provider.GetDevice().CreateCommandEncoder();
  u64 readback_offset = 0;
  for (auto [first, count] : merged) {
    const u64 size = u64(count) << page_size_log2;
    encoder.CopyBufferToBuffer(buffer_, u64(first) << page_size_log2, readback, readback_offset,
                               size);
    readback_offset += size;
  }
  wgpu::CommandBuffer commands = encoder.Finish();
  provider.GetQueue().Submit(1, &commands);
  bool mapped = false;
  provider.Wait(readback.MapAsync(wgpu::MapMode::Read, 0, descriptor.size,
                                  wgpu::CallbackMode::WaitAnyOnly,
                                  [&mapped](wgpu::MapAsyncStatus status, wgpu::StringView) {
                                    mapped = status == wgpu::MapAsyncStatus::Success;
                                  }));
  if (!mapped) {
    return -1;
  }
  const u8* gpu = static_cast<const u8*>(readback.GetConstMappedRange(0, descriptor.size));
  const u32 page_size = u32(1) << page_size_log2;
  i64 mismatches = 0;
  u64 compared = 0;
  {
    // Holding the lock keeps the guest from invalidating a page while it is compared.
    auto lock = AcquireLock();
    readback_offset = 0;
    for (auto [first, count] : merged) {
      for (u32 page = first; page < first + count && readback_offset < descriptor.size; ++page) {
        const u32 address = page << page_size_log2;
        if (IsRangeValid(lock, address, page_size)) {
          const u8* cpu = GetPhysicalForRead(GetMemory(), address, page_size);
          if (cpu && std::memcmp(cpu, gpu + readback_offset, page_size) != 0) {
            if (mismatches < 8) {
              REXGPU_WARN("WebGPU shared memory: page 0x{:08X} differs from guest memory",
                          address);
            }
            ++mismatches;
          }
          ++compared;
        }
        readback_offset += page_size;
      }
    }
  }
  readback.Unmap();
  REXGPU_INFO("WebGPU shared memory: verified {} valid pages of {} read back, {} differ", compared,
              total_pages, mismatches);
  return mismatches;
}

}  // namespace rex::gpu::webgpu
