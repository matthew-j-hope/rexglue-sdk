/**
 * @file        gpu/xenos/webgpu/webgpu_command_processor.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_command_processor.h"

#include <algorithm>
#include <bit>
#include <cstring>

#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>

#include <rex/bit.h>
#include <rex/logging/log_category.h>
#include <rex/math.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/texture.h>

#include "gpu/xenos/host/present_policy.h"
#include "gpu/xenos/host/webgpu/webgpu_presenter.h"
#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/host/webgpu/webgpu_settings.h"
#include "gpu/xenos/host/webgpu/webgpu_upload_buffer_pool.h"
#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/webgpu/webgpu_pipeline_cache.h"
#include "gpu/xenos/webgpu/webgpu_primitive_processor.h"
#include "gpu/xenos/webgpu/webgpu_shared_memory.h"
#include "gpu/xenos/xenos_graphics_driver_base.h"

namespace rex::gpu::webgpu {

namespace {

u32 ApplyEndian(u32 value, xenos::Endian endian) {
  switch (endian) {
    case xenos::Endian::k8in16:
      return ((value & 0x00FF00FFu) << 8) | ((value & 0xFF00FF00u) >> 8);
    case xenos::Endian::k8in32:
      return std::byteswap(value);
    case xenos::Endian::k16in32:
      return std::rotl(value, 16);
    default:
      return value;
  }
}

}  // namespace

WebGPUCommandProcessor::WebGPUCommandProcessor(XenosGraphicsDriverBase* graphics_system,
                                               const TitleInfo& info, IPhysicalMemory& memory,
                                               IPhysicalWriteWatch& watch,
                                               IGuestInterrupts& interrupts)
    : CommandProcessor(graphics_system, info, memory, watch, interrupts) {}

WebGPUCommandProcessor::~WebGPUCommandProcessor() = default;

bool WebGPUCommandProcessor::SetupContext() {
  provider_ = static_cast<const WebGPUProvider*>(graphics_system_->GetProvider());
  if (!provider_) {
    REXGPU_ERROR("WebGPU: no provider for the command processor");
    return false;
  }
  upload_buffer_pool_ = std::make_unique<WebGPUUploadBufferPool>(*provider_);
  shared_memory_ = std::make_unique<WebGPUSharedMemory>(*this, physical_memory_, write_watch_);
  if (!shared_memory_->Initialize()) {
    REXGPU_ERROR("WebGPU: failed to initialize the shared memory");
    return false;
  }
  primitive_processor_ = std::make_unique<WebGPUPrimitiveProcessor>(
      *register_file_, GetXenosSettings(), physical_memory_, write_watch_, *shared_memory_, *this);
  if (!primitive_processor_->Initialize()) {
    REXGPU_ERROR("WebGPU: failed to initialize the primitive processor");
    return false;
  }
  pipeline_cache_ = std::make_unique<WebGPUPipelineCache>(*this, *register_file_);
  if (!pipeline_cache_->Initialize()) {
    REXGPU_ERROR("WebGPU: failed to initialize the pipeline cache");
    return false;
  }
  verify_shared_memory_interval_ =
      static_cast<u32>(std::max(0, provider_->GetSettings().verify_shared_memory.Get()));
  shared_memory_->SetRecordUploads(verify_shared_memory_interval_ != 0);
  REXGPU_INFO("WebGPU: shared memory is a {} MB buffer", SharedMemory::kBufferSize >> 20);
  return true;
}

void WebGPUCommandProcessor::ShutdownContext() {
  if (provider_) {
    Submit();
    provider_->WaitForIdle();
  }
  pipeline_cache_.reset();
  primitive_processor_.reset();
  shared_memory_.reset();
  command_encoder_ = nullptr;
  upload_buffer_pool_.reset();
  provider_ = nullptr;
}

void WebGPUCommandProcessor::ClearCaches() {
  CommandProcessor::ClearCaches();
  if (shared_memory_) {
    shared_memory_->ClearCache();
  }
}

void WebGPUCommandProcessor::InvalidateGPUMemory() {
  if (shared_memory_) {
    shared_memory_->InvalidateAllPages();
  }
}

const wgpu::CommandEncoder& WebGPUCommandProcessor::GetCommandEncoder() {
  if (!command_encoder_) {
    command_encoder_ = provider_->GetDevice().CreateCommandEncoder();
  }
  return command_encoder_;
}

void WebGPUCommandProcessor::Submit() {
  if (!command_encoder_) {
    return;
  }
  // The staging pages must be unmapped before the copies from them run.
  upload_buffer_pool_->FlushBeforeSubmit();
  if (primitive_processor_) {
    primitive_processor_->FlushBeforeSubmit();
  }
  wgpu::CommandBuffer commands = command_encoder_.Finish();
  command_encoder_ = nullptr;
  provider_->GetQueue().Submit(1, &commands);
}

void WebGPUCommandProcessor::PrepareForWait() {
  // The guest may wait on work that reads what was uploaded; send it before sleeping.
  if (provider_) {
    Submit();
  }
  CommandProcessor::PrepareForWait();
}

Shader* WebGPUCommandProcessor::LoadShader(xenos::ShaderType shader_type, u32,
                                           const u32* host_address, u32 dword_count) {
  const u64 hash = XXH3_64bits(host_address, dword_count * sizeof(u32));
  return pipeline_cache_->LoadShader(shader_type, host_address, dword_count, hash);
}

bool WebGPUCommandProcessor::IssueDraw(xenos::PrimitiveType, u32, IndexBuffer*, bool) {
  if (!shared_memory_) {
    return true;
  }
  const xenos::RegisterFile& regs = *register_file_;
  if (regs.Get<xenos::reg::RB_MODECONTROL>().edram_mode == xenos::EDRAMMode::kCopy) {
    // Resolves arrive through IssueCopy.
    return true;
  }

  auto* vertex_shader = static_cast<WebGPUShader*>(GetActiveVertexShader());
  if (!vertex_shader) {
    return false;
  }
  pipeline_cache_->AnalyzeShaderUcode(*vertex_shader);
  const bool memexport_used_vertex = vertex_shader->GetMemExportEMWritten() != 0;
  const xenos::EDRAMMode edram_mode = regs.Get<xenos::reg::RB_MODECONTROL>().edram_mode;
  const bool primitive_polygonal = draw_state::IsPrimitivePolygonal(regs);
  auto* bound_pixel_shader = static_cast<WebGPUShader*>(GetActivePixelShader());
  if (bound_pixel_shader) {
    pipeline_cache_->AnalyzeShaderUcode(*bound_pixel_shader);
  }
  // Memexport is not emulated yet (fragment stores are possible in WebGPU, vertex ones are not).
  bool is_rasterization_done =
      draw_state::IsRasterizationPotentiallyDone(regs, primitive_polygonal, false);
  if (regs.Get<xenos::reg::RB_SURFACE_INFO>().surface_pitch == 0 && is_rasterization_done) {
    return true;
  }
  WebGPUShader* pixel_shader = nullptr;
  if (is_rasterization_done) {
    if (edram_mode == xenos::EDRAMMode::kColorDepth && bound_pixel_shader &&
        draw_state::IsPixelShaderNeededWithRasterization(*bound_pixel_shader, regs)) {
      pixel_shader = bound_pixel_shader;
    }
  } else {
    if (memexport_used_vertex) {
      ++draws_memexport_skipped_;
    }
    return true;
  }
  if (memexport_used_vertex || (pixel_shader && pixel_shader->GetMemExportEMWritten())) {
    // The translator needs memory stores to translate memexport; not emulated yet.
    ++draws_memexport_skipped_;
    return true;
  }
  if (!draw_state::IsRasterizationDone(regs, primitive_polygonal, false)) {
    return true;
  }

  const xenos::reg::RB_DEPTHCONTROL normalized_depth_control =
      draw_state::GetNormalizedDepthControl(regs);
  u32 ps_param_gen_pos = UINT32_MAX;
  const u32 interpolator_mask =
      pixel_shader ? (vertex_shader->GetWritesInterpolators() &
                      pixel_shader->GetInterpolatorInputMask(
                          regs.Get<xenos::reg::SQ_PROGRAM_CNTL>(),
                          regs.Get<xenos::reg::SQ_CONTEXT_MISC>(), ps_param_gen_pos))
                   : 0;

  PrimitiveProcessor::ProcessingResult primitive_processing_result;
  if (!primitive_processor_->Process(primitive_processing_result)) {
    REXGPU_WARN("WebGPU: primitive processing failed");
    return false;
  }
  if (!primitive_processing_result.host_draw_vertex_count) {
    return true;
  }
  const Shader::HostVertexShaderType host_vertex_shader_type =
      primitive_processing_result.host_vertex_shader_type;
  if (host_vertex_shader_type != Shader::HostVertexShaderType::kVertex &&
      host_vertex_shader_type != Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
      host_vertex_shader_type != Shader::HostVertexShaderType::kRectangleListAsTriangleStrip) {
    // Tessellation needs tessellation shaders, which WebGPU lacks.
    ++draws_unsupported_;
    return true;
  }
  const SPIRVShaderTranslator::Modification vertex_shader_modification =
      pipeline_cache_->GetCurrentVertexShaderModification(
          *vertex_shader, host_vertex_shader_type, interpolator_mask,
          ps_param_gen_pos != UINT32_MAX);
  const SPIRVShaderTranslator::Modification pixel_shader_modification =
      pixel_shader ? pipeline_cache_->GetCurrentPixelShaderModification(
                         *pixel_shader, interpolator_mask, ps_param_gen_pos,
                         normalized_depth_control, false, false)
                   : SPIRVShaderTranslator::Modification(0);
  auto* vertex_shader_translation = static_cast<WebGPUShader::WebGPUTranslation*>(
      vertex_shader->GetOrCreateTranslation(vertex_shader_modification.value));
  auto* pixel_shader_translation =
      pixel_shader ? static_cast<WebGPUShader::WebGPUTranslation*>(
                         pixel_shader->GetOrCreateTranslation(pixel_shader_modification.value))
                   : nullptr;
  if (!pipeline_cache_->TranslateShaders(vertex_shader_translation, pixel_shader_translation)) {
    ++draws_shader_failed_;
    return true;
  }

  if (!RequestVertexBuffers(*vertex_shader)) {
    return false;
  }
  ++draws_ready_;
  return true;
}

bool WebGPUCommandProcessor::RequestVertexBuffers(const Shader& vertex_shader) {
  // Every draw re-checks its ranges; the check is a bitmap lookup when nothing changed. The
  // Vulkan and D3D12 backends skip it while a fetch constant stays the same within a frame.
  std::pair<u32, u32> ranges[96];
  size_t range_count = 0;
  const Shader::ConstantRegisterMap& constant_map = vertex_shader.GetConstantRegisterMap();
  for (u32 i = 0; i < rex::CountOf(constant_map.vertex_fetch_bitmap); ++i) {
    u32 bits = constant_map.vertex_fetch_bitmap[i];
    u32 j;
    while (rex::bit_scan_forward(bits, &j)) {
      bits &= ~(u32(1) << j);
      const u32 vfetch_index = i * 32 + j;
      const xenos::VertexFetch vfetch = register_file_->GetVertexFetch(vfetch_index);
      if (vfetch.type != xenos::FetchConstantType::kVertex &&
          !(vfetch.type == xenos::FetchConstantType::kInvalidVertex &&
            GetXenosSettings().allow_invalid_fetch_constants.Get())) {
        REXGPU_WARN("WebGPU: vertex fetch constant {} ({:08X} {:08X}) is invalid", vfetch_index,
                    vfetch.dword_0, vfetch.dword_1);
        return false;
      }
      ranges[range_count++] = {vfetch.address << 2, vfetch.size << 2};
    }
  }
  if (!shared_memory_->RequestRanges(ranges, range_count)) {
    REXGPU_WARN("WebGPU: failed to upload the vertex buffers of a draw");
    return false;
  }
  return true;
}

bool WebGPUCommandProcessor::IssueCopy() {
  return true;
}

bool WebGPUCommandProcessor::ReadFrontBuffer(u32& width_out, u32& height_out) {
  const xenos::TextureFetch fetch = register_file_->GetTextureFetch(0);
  if (fetch.type != xenos::FetchConstantType::kTexture ||
      fetch.dimension != xenos::DataDimension::k2DOrStacked || fetch.base_address == 0) {
    return false;
  }
  if (fetch.format != xenos::TextureFormat::k_8_8_8_8) {
    static bool logged = false;
    if (!logged) {
      logged = true;
      REXGPU_WARN("WebGPU: front buffer format {} is not read yet",
                  static_cast<u32>(fetch.format));
    }
    return false;
  }
  const u32 width = fetch.size_2d.width + 1;
  const u32 height = fetch.size_2d.height + 1;
  // Row pitch in texels, a multiple of 32.
  const u32 pitch = fetch.pitch ? (fetch.pitch << 5) : ((width + 31) & ~u32(31));
  const u32 rows = fetch.tiled ? ((height + 31) & ~u32(31)) : height;
  const u32 base = fetch.base_address << 12;
  auto span = physical_memory_.GetReadOnlyPhysicalSpan({base, pitch * rows * 4});
  if (!span) {
    return false;
  }
  const std::byte* source = span.value().data();

  // Output channel i takes guest component swizzle_i; 4 and 5 are the constants 0 and 1.
  u32 shifts[4];
  u32 constants[4];
  for (u32 i = 0; i < 4; ++i) {
    const u32 component = (fetch.swizzle >> (3 * i)) & 7;
    shifts[i] = component < 4 ? component * 8 : 32;
    constants[i] = component == xenos::REXGPU_SWIZZLE_1 ? 0xFFu : 0u;
  }

  front_buffer_rgba8_.resize(size_t(width) * height);
  u32* dest = front_buffer_rgba8_.data();
  for (u32 y = 0; y < height; ++y) {
    for (u32 x = 0; x < width; ++x) {
      const u32 offset = fetch.tiled ? static_cast<u32>(xenos::GetTiledOffset2D(
                                           static_cast<i32>(x), static_cast<i32>(y), pitch, 2))
                                     : (y * pitch + x) * 4;
      u32 value;
      std::memcpy(&value, source + offset, sizeof(value));
      value = ApplyEndian(value, fetch.endianness);
      u32 rgba = 0;
      for (u32 i = 0; i < 4; ++i) {
        const u32 component = shifts[i] < 32 ? (value >> shifts[i]) & 0xFFu : constants[i];
        rgba |= component << (8 * i);
      }
      *dest++ = rgba;
    }
  }
  static bool described = false;
  if (!described) {
    described = true;
    size_t nonzero = 0;
    for (u32 pixel : front_buffer_rgba8_) {
      nonzero += (pixel & 0x00FFFFFFu) != 0;
    }
    REXGPU_INFO(
        "WebGPU: front buffer at 0x{:08X}, {}x{}, pitch {}, tiled {}, endian {}, swizzle 0x{:03X}, "
        "{} of {} pixels not black",
        base, width, height, pitch, u32(fetch.tiled), static_cast<u32>(fetch.endianness),
        u32(fetch.swizzle), nonzero, front_buffer_rgba8_.size());
  }
  width_out = width;
  height_out = height;
  return true;
}

void WebGPUCommandProcessor::IssueSwap(u32, u32 frontbuffer_width, u32 frontbuffer_height) {
  if (!graphics_system_ || !provider_) {
    return;
  }
  Submit();
  primitive_processor_->EndFrame();
  ++swap_count_;
  if (swap_count_ % 600 == 0) {
    REXGPU_INFO(
        "WebGPU: {} draws ready, {} with rejected shaders, {} unsupported, {} with memexport "
        "skipped",
        draws_ready_, draws_shader_failed_, draws_unsupported_, draws_memexport_skipped_);
  }
  if (verify_shared_memory_interval_ && swap_count_ % verify_shared_memory_interval_ == 0) {
    shared_memory_->VerifyValidPages();
  }
  Presenter* presenter = graphics_system_->GetHostPresenter();
  if (!presenter) {
    return;
  }
  u32 texture_width, texture_height;
  if (!ReadFrontBuffer(texture_width, texture_height)) {
    return;
  }
  // The texture may be padded; the swap packet gives the visible size.
  const u32 output_width =
      frontbuffer_width ? std::min(frontbuffer_width, texture_width) : texture_width;
  const u32 output_height =
      frontbuffer_height ? std::min(frontbuffer_height, texture_height) : texture_height;

  const VideoMode video_mode = title_info_.video_mode;
  u32 display_width = std::max(static_cast<u32>(1), video_mode.width);
  u32 display_height = std::max(static_cast<u32>(1), video_mode.height);
  TryParsePresentAspect(GetXenosSettings().present_aspect.Get(), display_width, display_height);

  presenter->RefreshGuestOutput(
      output_width, output_height, display_width, display_height,
      [this, output_width, output_height, texture_width](
          Presenter::GuestOutputRefreshContext& context) -> bool {
        auto& webgpu_context =
            static_cast<WebGPUPresenter::WebGPUGuestOutputRefreshContext&>(context);
        webgpu_context.SetIs8bpc(true);
        wgpu::TexelCopyTextureInfo destination{};
        destination.texture = webgpu_context.GetTexture();
        wgpu::TexelCopyBufferLayout layout{};
        layout.bytesPerRow = texture_width * 4;
        layout.rowsPerImage = output_height;
        wgpu::Extent3D size = {output_width, output_height, 1};
        provider_->GetQueue().WriteTexture(&destination, front_buffer_rgba8_.data(),
                                           size_t(texture_width) * output_height * 4, &layout,
                                           &size);
        return true;
      });
}

}  // namespace rex::gpu::webgpu
