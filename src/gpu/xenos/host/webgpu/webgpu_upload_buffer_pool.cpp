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
    if (offset + minimum > page->data.size()) {
      page = nullptr;
    }
  }
  if (!page) {
    // A request larger than a page gets a page of its own size.
    const u64 new_size = std::max(page_size_, (size + 255) & ~u64(255));
    if (new_size == page_size_ && !free_pages_.empty()) {
      pages_.push_back(std::move(free_pages_.back()));
      free_pages_.pop_back();
    } else {
      wgpu::BufferDescriptor descriptor{};
      descriptor.label = "upload";
      descriptor.size = new_size;
      descriptor.usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
      Page new_page;
      new_page.buffer = provider_.GetDevice().CreateBuffer(&descriptor);
      if (!new_page.buffer) {
        REXGPU_ERROR("WebGPU: failed to create a {} KB upload buffer", new_size >> 10);
        return nullptr;
      }
      new_page.data.resize(new_size);
      pages_.push_back(std::move(new_page));
    }
    page = &pages_.back();
    page->used = 0;
    offset = 0;
  }
  size_out = std::min(size, page->data.size() - offset);
  // Keep partial results a multiple of the alignment, so the next part stays aligned too.
  if (size_out < size) {
    size_out &= ~(alignment - 1);
  }
  page->used = offset + size_out;
  buffer_out = page->buffer;
  offset_out = offset;
  return page->data.data() + offset;
}

void WebGPUUploadBufferPool::FlushBeforeSubmit() {
  if (pages_.empty()) {
    return;
  }
  const wgpu::Queue& queue = provider_.GetQueue();
  for (Page& page : pages_) {
    const u64 used = (page.used + 3) & ~u64(3);
    if (used) {
      queue.WriteBuffer(page.buffer, 0, page.data.data(), used);
    }
    page.used = 0;
    // Oversized pages are dropped; WebGPU keeps the buffer until the GPU is done with it. Few
    // are kept: the host memory is the browser's scarce heap (a submit rarely uses two).
    if (page.data.size() == page_size_ && free_pages_.size() < 2) {
      free_pages_.push_back(std::move(page));
    }
  }
  pages_.clear();
}

}  // namespace rex::gpu::webgpu
