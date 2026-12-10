/**
 * @file        kernel/xboxkrnl/xboxkrnl_ldi.cpp
 * @brief       LDICreateDecompression, LDIDecompress and the other LDI exports.
 *
 * The Xbox 360 kernel exposes its LZX decompressor as the LDI library. A title hands it a
 * compressed stream one block at a time: each block holds exactly one LZX frame (32768 bytes of
 * output, fewer for the last frame), the caller asks for that frame's exact uncompressed size,
 * and the window and Huffman trees carry over from block to block until a reset.
 *
 * Results use the LDI numbering (0 = no error), not NTSTATUS.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include <lzx.h>
#include <mspack.h>

#include <rex/kernel/title_runtime.h>
#include <rex/logging/log_category.h>
#include <rex/memory/mapped_ptr.h>
#include <rex/ppc/hook.h>
#include <rex/types.h>

namespace rex::kernel::xboxkrnl {

namespace {

enum LdiError : u32 {
  kLdiErrorNoError = 0,
  kLdiErrorFailed = 1,
  kLdiErrorConfiguration = 2,
  kLdiErrorBufferOverflow = 3,
  kLdiErrorInsufficientMemory = 4,
};

constexpr u32 kFrameSize = 32768;
constexpr u32 kMinWindowSize = 32 * 1024;
constexpr u32 kMaxWindowSize = 2 * 1024 * 1024;
constexpr u32 kSourceBufferSlack = 256;
// A whole block is read in one go, so the input buffer only has to outsize the largest block.
constexpr int kInputBufferSize = 0x10000;

struct CallBuffers {
  const u8* src = nullptr;
  u32 src_size = 0;
  u32 src_offset = 0;
  u8* dst = nullptr;
  u32 dst_capacity = 0;
  u32 dst_size = 0;
};

int LdiRead(mspack_file* file, void* buffer, int count) {
  // A short read, and nothing at all once the block is used up, marks the end of the input.
  auto* buffers = reinterpret_cast<CallBuffers*>(file);
  if (count <= 0) {
    return 0;
  }
  const u32 served =
      std::min(static_cast<u32>(count), buffers->src_size - buffers->src_offset);
  if (served) {
    std::memcpy(buffer, buffers->src + buffers->src_offset, served);
    buffers->src_offset += served;
  }
  return static_cast<int>(served);
}

int LdiWrite(mspack_file* file, void* buffer, int count) {
  auto* buffers = reinterpret_cast<CallBuffers*>(file);
  if (count <= 0) {
    return count;
  }
  const u32 wanted = static_cast<u32>(count);
  if (wanted > buffers->dst_capacity - buffers->dst_size) {
    return 0;  // a short write tells mspack the output does not fit
  }
  std::memcpy(buffers->dst + buffers->dst_size, buffer, wanted);
  buffers->dst_size += wanted;
  return count;
}

void* LdiAlloc(mspack_system*, size_t bytes) {
  return std::calloc(bytes, 1);
}

void LdiFree(void* ptr) {
  std::free(ptr);
}

void LdiCopy(void* source, void* destination, size_t chars) {
  std::memcpy(destination, source, chars);
}

class LzxContext {
 public:
  explicit LzxContext(int window_bits) : window_bits_(window_bits) {
    system_.read = LdiRead;
    system_.write = LdiWrite;
    system_.alloc = LdiAlloc;
    system_.free = LdiFree;
    system_.copy = LdiCopy;
  }
  ~LzxContext() {
    if (stream_) {
      lzxd_free(stream_);
    }
  }

  bool CreateStream() {
    if (stream_) {
      lzxd_free(stream_);
      stream_ = nullptr;
    }
    // Reset interval zero: the stream never resets itself. The output length is set per block.
    auto* handle = reinterpret_cast<mspack_file*>(&buffers_);
    stream_ = lzxd_init(&system_, handle, handle, window_bits_, 0, kInputBufferSize, 0, 0);
    return stream_ != nullptr;
  }

  u32 Decompress(const u8* src, u32 src_size, u8* dst, u32 dst_capacity, u32* out_size) {
    *out_size = 0;
    if (!stream_) {
      return kLdiErrorInsufficientMemory;
    }
    if (!dst || !dst_capacity) {
      return kLdiErrorBufferOverflow;
    }
    if (!src || !src_size) {
      return kLdiErrorFailed;
    }
    const u32 expected = std::min(dst_capacity, kFrameSize);

    buffers_ = {src, src_size, 0, dst, dst_capacity, 0};

    // Each block starts on a fresh bit reader: what the decoder read beyond the previous frame
    // was that frame's padding, and the next frame's bytes are all in this block.
    stream_->i_ptr = stream_->inbuf;
    stream_->i_end = stream_->inbuf;
    stream_->bit_buffer = 0;
    stream_->bits_left = 0;
    stream_->input_end = 0;
    // Telling the decoder where the output ends makes a short last frame decode as final.
    lzxd_set_output_length(stream_, stream_->offset + expected);

    // mspack decodes one frame ahead when a request ends exactly on a frame boundary, and that
    // frame's bytes are in a block that has not arrived yet. Stop one byte short, then collect
    // the already-decoded byte with a second call.
    const bool on_boundary = expected == kFrameSize;
    int error = lzxd_decompress(stream_, on_boundary ? expected - 1 : expected);
    if (!error && on_boundary) {
      error = lzxd_decompress(stream_, 1);
    }

    const u32 produced = buffers_.dst_size;
    buffers_ = CallBuffers();
    if (error != MSPACK_ERR_OK) {
      return kLdiErrorFailed;
    }
    *out_size = produced;
    return kLdiErrorNoError;
  }

  lzxd_stream* stream() const { return stream_; }
  int window_bits() const { return window_bits_; }

 private:
  int window_bits_;
  CallBuffers buffers_;
  mspack_system system_{};
  lzxd_stream* stream_ = nullptr;
};

std::mutex g_contexts_mutex;
std::unordered_map<u32, LzxContext*> g_contexts;
u32 g_next_context = 1;

LzxContext* FindContext(u32 handle) {
  std::lock_guard lock(g_contexts_mutex);
  const auto it = g_contexts.find(handle);
  return it != g_contexts.end() ? it->second : nullptr;
}

}  // namespace

u32 LDICreateDecompression_entry(MappedU32 block_max_ptr, MappedU32 configuration_ptr,
                                 u32 alloc_callback, u32 free_callback,
                                 MappedVoid context_memory_ptr, MappedU32 src_buffer_min_ptr,
                                 MappedU32 context_ptr) {
  (void)alloc_callback;
  (void)free_callback;
  (void)context_memory_ptr;
  if (!block_max_ptr || !configuration_ptr || !context_ptr) {
    return kLdiErrorConfiguration;
  }
  const u32 block_max = *block_max_ptr;
  const u32 window_size = *configuration_ptr;  // the configuration starts with the window size
  if (!block_max || block_max > kFrameSize || window_size < kMinWindowSize ||
      window_size > kMaxWindowSize || (window_size & (window_size - 1))) {
    std::fprintf(stderr, "[ldi] bad configuration block_max=0x%X window=0x%X\n", block_max,
                 window_size);
    return kLdiErrorConfiguration;
  }
  int window_bits = 0;
  while ((1u << window_bits) < window_size) {
    ++window_bits;
  }

  auto* context = new LzxContext(window_bits);
  if (!context->CreateStream()) {
    delete context;
    return kLdiErrorInsufficientMemory;
  }
  if (src_buffer_min_ptr) {
    *src_buffer_min_ptr = block_max + kSourceBufferSlack;
  }
  u32 handle;
  {
    std::lock_guard lock(g_contexts_mutex);
    handle = g_next_context++;
    g_contexts[handle] = context;
  }
  *context_ptr = handle;
  return kLdiErrorNoError;
}

u32 LDIDecompress_entry(u32 handle, MappedVoid source_ptr, u32 source_size,
                        MappedVoid destination_ptr, MappedU32 destination_size_ptr) {
  if (!destination_size_ptr) {
    return kLdiErrorFailed;
  }
  LzxContext* context = FindContext(handle);
  if (!context) {
    *destination_size_ptr = 0;
    return kLdiErrorFailed;
  }
  const u32 capacity = *destination_size_ptr;
  u32 produced = 0;
  const u32 result = context->Decompress(
      source_ptr ? static_cast<const u8*>(source_ptr.GetHostPtr()) : nullptr, source_size,
      destination_ptr ? static_cast<u8*>(destination_ptr.GetHostPtr()) : nullptr, capacity,
      &produced);
  *destination_size_ptr = produced;
  if (result != kLdiErrorNoError) {
    std::fprintf(stderr, "[ldi] FAIL h=%u src=%u dst=%u result=%u\n", handle, source_size,
                 capacity, result);
  }
  return result;
}

u32 LDIResetDecompression_entry(u32 handle) {
  LzxContext* context = FindContext(handle);
  if (!context) {
    return kLdiErrorFailed;
  }
  return context->CreateStream() ? kLdiErrorNoError : kLdiErrorInsufficientMemory;
}

u32 LDISetWindowData_entry(u32 handle, MappedVoid data_ptr, u32 size) {
  LzxContext* context = FindContext(handle);
  if (!context || !context->stream() || !data_ptr || !size) {
    return kLdiErrorFailed;
  }
  lzxd_stream* stream = context->stream();
  const u32 window_size = 1u << context->window_bits();
  const u32 copy_size = std::min(size, window_size);
  const u32 padding = window_size - copy_size;
  std::memset(stream->window, 0, padding);
  std::memcpy(stream->window + padding, data_ptr.GetHostPtr(), copy_size);
  stream->ref_data_size = window_size;
  return kLdiErrorNoError;
}

u32 LDIDestroyDecompression_entry(u32 handle) {
  LzxContext* context = nullptr;
  {
    std::lock_guard lock(g_contexts_mutex);
    const auto it = g_contexts.find(handle);
    if (it != g_contexts.end()) {
      context = it->second;
      g_contexts.erase(it);
    }
  }
  if (!context) {
    return kLdiErrorFailed;
  }
  delete context;
  return kLdiErrorNoError;
}

}  // namespace rex::kernel::xboxkrnl

REX_EXPORT(__imp__LDICreateDecompression, rex::kernel::xboxkrnl::LDICreateDecompression_entry)
REX_EXPORT(__imp__LDIDecompress, rex::kernel::xboxkrnl::LDIDecompress_entry)
REX_EXPORT(__imp__LDIResetDecompression, rex::kernel::xboxkrnl::LDIResetDecompression_entry)
REX_EXPORT(__imp__LDISetWindowData, rex::kernel::xboxkrnl::LDISetWindowData_entry)
REX_EXPORT(__imp__LDIDestroyDecompression, rex::kernel::xboxkrnl::LDIDestroyDecompression_entry)
