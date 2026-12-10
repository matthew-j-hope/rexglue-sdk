/**
 * @file        gpu/xenos/host/webgpu/webgpu_upload_buffer_pool.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/host/webgpu/webgpu_upload_buffer_pool.h"

#include <algorithm>

#include <rex/logging/log_category.h>

#include "gpu/xenos/host/webgpu/webgpu_provider.h"

namespace rex::gpu::webgpu {

WebGPUUploadBufferPool::WebGPUUploadBufferPool(const WebGPUProvider& provider, u64 page_size)
    : provider_(provider), page_size_(page_size) {}

WebGPUUploadBufferPool::~WebGPUUploadBufferPool() {
  FlushBeforeSubmit();
}

u8* WebGPUUploadBufferPool::Request(u64 size, u64 alignment, u64 minimum, wgpu::Buffer& buffer_out,
                                    u64& offset_out, u64& size_out) {
  minimum = std::min(minimum, size);
  Page* page = pages_.empty() ? nullptr : &pages_.back();
  u64 offset = 0;
  if (page) {
    offset = (page->used + alignment - 1) & ~(alignment - 1);
    if (offset + minimum > page->size) {
      page = nullptr;
    }
  }
  if (!page) {
    // A request larger than a page gets a page of its own size.
    const u64 new_size = std::max(page_size_, (size + 255) & ~u64(255));
    wgpu::BufferDescriptor descriptor{};
    descriptor.label = "upload";
    descriptor.size = new_size;
    descriptor.usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::MapWrite;
    descriptor.mappedAtCreation = true;
    Page new_page;
    new_page.buffer = provider_.GetDevice().CreateBuffer(&descriptor);
    if (!new_page.buffer) {
      REXGPU_ERROR("WebGPU: failed to create a {} KB upload buffer", new_size >> 10);
      return nullptr;
    }
    new_page.mapping = static_cast<u8*>(new_page.buffer.GetMappedRange(0, new_size));
    if (!new_page.mapping) {
      REXGPU_ERROR("WebGPU: failed to map a {} KB upload buffer", new_size >> 10);
      return nullptr;
    }
    new_page.size = new_size;
    pages_.push_back(std::move(new_page));
    page = &pages_.back();
    offset = 0;
  }
  size_out = std::min(size, page->size - offset);
  // Keep partial results a multiple of the alignment, so the next part stays aligned too.
  if (size_out < size) {
    size_out &= ~(alignment - 1);
  }
  page->used = offset + size_out;
  buffer_out = page->buffer;
  offset_out = offset;
  return page->mapping + offset;
}

void WebGPUUploadBufferPool::FlushBeforeSubmit() {
  for (Page& page : pages_) {
    page.buffer.Unmap();
  }
  pages_.clear();
}

}  // namespace rex::gpu::webgpu
