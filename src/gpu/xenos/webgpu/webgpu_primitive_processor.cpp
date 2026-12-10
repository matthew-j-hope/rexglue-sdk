/**
 * @file        gpu/xenos/webgpu/webgpu_primitive_processor.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_primitive_processor.h"

#include <algorithm>

#include <rex/logging/log_category.h>

#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/webgpu/webgpu_command_processor.h"

namespace rex::gpu::webgpu {

namespace {
constexpr u64 kArenaSize = u64(4) << 20;
}  // namespace

WebGPUPrimitiveProcessor::~WebGPUPrimitiveProcessor() {
  Shutdown();
}

bool WebGPUPrimitiveProcessor::Initialize() {
  // Full 32-bit indices; no fans, line loops or geometry shader expansion.
  if (!InitializeCommon(true, false, false, false, false, false)) {
    Shutdown();
    return false;
  }
  return true;
}

void WebGPUPrimitiveProcessor::Shutdown() {
  converted_.clear();
  arenas_.clear();
  builtin_index_buffer_ = nullptr;
  ShutdownCommon();
}

bool WebGPUPrimitiveProcessor::InitializeBuiltinIndexBuffer(
    size_t size_bytes, std::function<void(void*)> fill_callback) {
  const WebGPUProvider& provider = command_processor_.GetProvider();
  wgpu::BufferDescriptor descriptor{};
  descriptor.label = "built-in indices";
  descriptor.size = (size_bytes + 3) & ~size_t(3);
  descriptor.usage = wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst;
  descriptor.mappedAtCreation = true;
  builtin_index_buffer_ = provider.GetDevice().CreateBuffer(&descriptor);
  if (!builtin_index_buffer_) {
    REXGPU_ERROR("WebGPU: failed to create the {}-byte built-in index buffer", size_bytes);
    return false;
  }
  fill_callback(builtin_index_buffer_.GetMappedRange(0, descriptor.size));
  builtin_index_buffer_.Unmap();
  return true;
}

void* WebGPUPrimitiveProcessor::RequestHostConvertedIndexBufferForCurrentFrame(
    xenos::IndexFormat format, u32 index_count, bool coalign_for_simd,
    u32 coalignment_original_address, size_t& driver_handle_out) {
  const u64 index_size = format == xenos::IndexFormat::kInt16 ? sizeof(u16) : sizeof(u32);
  const u64 size =
      index_size * index_count + (coalign_for_simd ? REXGPU_PRIMITIVE_PROCESSOR_SIMD_SIZE : 0);
  Arena* arena = arenas_.empty() ? nullptr : &arenas_.back();
  u64 offset = 0;
  if (arena) {
    offset = (arena->used + 3) & ~u64(3);
    if (offset + size > arena->data.size()) {
      arena = nullptr;
    }
  }
  if (!arena) {
    wgpu::BufferDescriptor descriptor{};
    descriptor.label = "converted indices";
    descriptor.size = std::max(kArenaSize, (size + 3) & ~u64(3));
    descriptor.usage = wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst;
    Arena new_arena;
    new_arena.buffer = command_processor_.GetProvider().GetDevice().CreateBuffer(&descriptor);
    if (!new_arena.buffer) {
      return nullptr;
    }
    new_arena.data.resize(descriptor.size);
    arenas_.push_back(std::move(new_arena));
    arena = &arenas_.back();
    offset = 0;
  }
  u8* mapping = arena->data.data() + offset;
  if (coalign_for_simd) {
    const ptrdiff_t coalignment = GetSIMDCoalignmentOffset(mapping, coalignment_original_address);
    mapping += coalignment;
    offset += coalignment;
  }
  arena->used = offset + index_size * index_count;
  driver_handle_out = converted_.size();
  converted_.push_back({arenas_.size() - 1, offset});
  return mapping;
}

void WebGPUPrimitiveProcessor::FlushBeforeSubmit() {
  const wgpu::Queue& queue = command_processor_.GetProvider().GetQueue();
  for (Arena& arena : arenas_) {
    const u64 end = (arena.used + 3) & ~u64(3);
    if (end > arena.flushed) {
      queue.WriteBuffer(arena.buffer, arena.flushed, arena.data.data() + arena.flushed,
                        end - arena.flushed);
      arena.flushed = end;
    }
  }
}

void WebGPUPrimitiveProcessor::EndFrame() {
  ClearPerFrameCache();
  converted_.clear();
  arenas_.clear();
}

}  // namespace rex::gpu::webgpu
