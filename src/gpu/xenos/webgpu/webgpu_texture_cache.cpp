/**
 * @file        gpu/xenos/webgpu/webgpu_texture_cache.cpp
 * @brief       WebGPU texture cache: guest textures untiled from the shared memory
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_texture_cache.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <numeric>
#include <string>

#include <rex/logging/log_category.h>
#include <rex/math.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/xenos/texture.h>

#include "gpu/xenos/host/webgpu/webgpu_provider.h"
#include "gpu/xenos/webgpu/webgpu_command_processor.h"
#include "gpu/xenos/webgpu/webgpu_shared_memory.h"
#include "gpu/xenos/webgpu/webgpu_spirv_util.h"

namespace rex::gpu::webgpu {

namespace shaders {
#include "../shaders/vulkan_spirv/texture_load_128bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_16bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_32bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_64bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_8bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt3aas1111_argb4_cs.h"
#include "../shaders/vulkan_spirv/texture_load_bgrg8_rgb8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_ctx1_cs.h"
#include "../shaders/vulkan_spirv/texture_load_depth_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_depth_unorm_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxn_rg8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt1_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt3_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt3a_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt5_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt5a_r8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_gbgr8_rgb8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r10g11b11_rgba16_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r10g11b11_rgba16_snorm_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r11g11b10_rgba16_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r11g11b10_rgba16_snorm_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r16_snorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r16_unorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r4g4b4a4_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g6b5_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rg16_snorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rg16_unorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rgba16_snorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rgba16_unorm_float_cs.h"
}  // namespace shaders

namespace {

/** Bind group of the load shader constants (the destination is 0, the source 1). */
constexpr u32 kLoadConstantsGroup = 2;

#define REX_WG_LOAD_SHADER(index, array) \
  code[index] = {shaders::array, sizeof(shaders::array), #array}

}  // namespace

std::array<WebGPUTextureCache::LoadShaderCode, TextureCache::kLoadShaderCount>
WebGPUTextureCache::GetLoadShaderCode() {
  std::array<LoadShaderCode, kLoadShaderCount> code{};
  REX_WG_LOAD_SHADER(kLoadShaderIndex8bpb, kTextureLoad8BPBCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndex16bpb, kTextureLoad16BPBCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndex32bpb, kTextureLoad32BPBCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndex64bpb, kTextureLoad64BPBCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndex128bpb, kTextureLoad128BPBCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexR5G6B5ToRGBA8, kTextureLoadR5G6B5RGBA8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexRGBA4ToRGBA8, kTextureLoadR4G4B4A4RGBA8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexGBGR8ToRGB8, kTextureLoadGBGR8RGB8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexBGRG8ToRGB8, kTextureLoadBGRG8RGB8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexR10G11B11ToRGBA16, kTextureLoadR10G11B11RGBA16CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexR10G11B11ToRGBA16SNorm, kTextureLoadR10G11B11RGBA16SNormCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexR11G11B10ToRGBA16, kTextureLoadR11G11B10RGBA16CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexR11G11B10ToRGBA16SNorm, kTextureLoadR11G11B10RGBA16SNormCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexR16UNormToFloat, kTextureLoadR16UNormFloatCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexR16SNormToFloat, kTextureLoadR16SNormFloatCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexRG16UNormToFloat, kTextureLoadRG16UNormFloatCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexRG16SNormToFloat, kTextureLoadRG16SNormFloatCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexRGBA16UNormToFloat, kTextureLoadRGBA16UNormFloatCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexRGBA16SNormToFloat, kTextureLoadRGBA16SNormFloatCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDXT1ToRGBA8, kTextureLoadDXT1RGBA8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDXT3ToRGBA8, kTextureLoadDXT3RGBA8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDXT5ToRGBA8, kTextureLoadDXT5RGBA8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDXNToRG8, kTextureLoadDXNRG8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDXT3A, kTextureLoadDXT3ACS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDXT3AAs1111ToARGB4, kTextureLoadDXT3AAS1111ARGB4CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDXT5AToR8, kTextureLoadDXT5AR8CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexCTX1, kTextureLoadCTX1CS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDepthUnorm, kTextureLoadDepthUNormCS);
  REX_WG_LOAD_SHADER(kLoadShaderIndexDepthFloat, kTextureLoadDepthFloatCS);
  return code;
}

#undef REX_WG_LOAD_SHADER

namespace {

/** Bytes per block of a host format, for memory accounting. */
u32 GetHostFormatBlockBytes(wgpu::TextureFormat format) {
  switch (format) {
    case wgpu::TextureFormat::R8Unorm:
    case wgpu::TextureFormat::R8Snorm:
      return 1;
    case wgpu::TextureFormat::RG8Unorm:
    case wgpu::TextureFormat::RG8Snorm:
    case wgpu::TextureFormat::R16Float:
      return 2;
    case wgpu::TextureFormat::RGBA16Float:
    case wgpu::TextureFormat::RG32Float:
    case wgpu::TextureFormat::BC1RGBAUnorm:
    case wgpu::TextureFormat::BC4RUnorm:
      return 8;
    case wgpu::TextureFormat::RGBA32Float:
    case wgpu::TextureFormat::BC2RGBAUnorm:
    case wgpu::TextureFormat::BC3RGBAUnorm:
    case wgpu::TextureFormat::BC5RGUnorm:
      return 16;
    default:
      return 4;
  }
}

}  // namespace

WebGPUTextureCache::WebGPUTexture::WebGPUTexture(WebGPUTextureCache& texture_cache,
                                                 const TextureKey& key, wgpu::Texture texture,
                                                 wgpu::TextureView view, u64 host_memory_usage)
    : Texture(texture_cache, key), texture_(std::move(texture)), view_(std::move(view)) {
  SetHostMemoryUsage(host_memory_usage);
}

WebGPUTextureCache::WebGPUTextureCache(WebGPUCommandProcessor& command_processor,
                                       const xenos::RegisterFile& register_file,
                                       const XenosSettings& settings,
                                       WebGPUSharedMemory& shared_memory)
    : TextureCache(register_file, settings, shared_memory, 1, 1),
      command_processor_(command_processor),
      webgpu_shared_memory_(shared_memory) {}

WebGPUTextureCache::~WebGPUTextureCache() {
  DestroyAllTextures(true);
  REXGPU_INFO("WebGPU: {} texture loads, {} failed", load_count_, load_failed_count_);
}

bool WebGPUTextureCache::Initialize() {
  InitializeHostFormats();
  // Compile them all in the background now (in parallel in the browser's GPU process, about
  // 0.4 s each there) rather than one at a time on first use.
  const WebGPUProvider& provider = command_processor_.GetProvider();
  static const std::array<LoadShaderCode, kLoadShaderCount> kCode = GetLoadShaderCode();
  for (size_t i = 0; i < kLoadShaderCount; ++i) {
    if (kCode[i].code) {
      load_pipelines_pending_[i] = StartPrebuiltComputePipeline(
          provider, kCode[i].code, kCode[i].size_bytes, kLoadConstantsGroup, kCode[i].name);
    }
  }
  return true;
}

void WebGPUTextureCache::InitializeHostFormats() {
  using F = wgpu::TextureFormat;
  using X = xenos::TextureFormat;
  auto set = [this](X guest, HostFormat format_unsigned, HostFormat format_signed, u32 swizzle) {
    HostFormatPair& pair = host_formats_[static_cast<u32>(guest)];
    pair.format_unsigned = format_unsigned;
    pair.format_signed = format_signed;
    pair.swizzle = swizzle;
  };
  const HostFormat none{};
  bc_supported_ =
      command_processor_.GetProvider().GetDevice().HasFeature(wgpu::FeatureName::TextureCompressionBC);
  if (!bc_supported_) {
    REXGPU_INFO("WebGPU: no BC texture compression, compressed textures load as RGBA8/RG8/R8");
  }
  // Formats without a host format keep the default (unsupported) entry with an RGBA swizzle.
  for (HostFormatPair& pair : host_formats_) {
    pair.swizzle = xenos::REXGPU_SWIZZLE_RGBA;
  }
  set(X::k_8, {kLoadShaderIndex8bpb, F::R8Unorm}, {kLoadShaderIndex8bpb, F::R8Snorm},
      xenos::REXGPU_SWIZZLE_RRRR);
  set(X::k_5_6_5, {kLoadShaderIndexR5G6B5ToRGBA8, F::RGBA8Unorm}, none,
      xenos::REXGPU_SWIZZLE_RGBB);
  set(X::k_8_8_8_8, {kLoadShaderIndex32bpb, F::RGBA8Unorm},
      {kLoadShaderIndex32bpb, F::RGBA8Snorm}, xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_2_10_10_10, {kLoadShaderIndex32bpb, F::RGB10A2Unorm}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_8_A, {kLoadShaderIndex8bpb, F::R8Unorm}, {kLoadShaderIndex8bpb, F::R8Snorm},
      xenos::REXGPU_SWIZZLE_RRRR);
  set(X::k_8_8, {kLoadShaderIndex16bpb, F::RG8Unorm}, {kLoadShaderIndex16bpb, F::RG8Snorm},
      xenos::REXGPU_SWIZZLE_RGGG);
  // No 4:2:2 formats in WebGPU.
  set(X::k_Cr_Y1_Cb_Y0_REP, {kLoadShaderIndexGBGR8ToRGB8, F::RGBA8Unorm}, none,
      xenos::REXGPU_SWIZZLE_RGBB);
  set(X::k_Y1_Cr_Y0_Cb_REP, {kLoadShaderIndexBGRG8ToRGB8, F::RGBA8Unorm}, none,
      xenos::REXGPU_SWIZZLE_RGBB);
  set(X::k_4_4_4_4, {kLoadShaderIndexRGBA4ToRGBA8, F::RGBA8Unorm}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  // Loaded as RGBA16 unorm or snorm and converted to float16 in a second pass.
  set(X::k_10_11_11, {kLoadShaderIndexR11G11B10ToRGBA16, F::RGBA16Float},
      {kLoadShaderIndexR11G11B10ToRGBA16SNorm, F::RGBA16Float}, xenos::REXGPU_SWIZZLE_RGBB);
  set(X::k_11_11_10, {kLoadShaderIndexR10G11B11ToRGBA16, F::RGBA16Float},
      {kLoadShaderIndexR10G11B11ToRGBA16SNorm, F::RGBA16Float}, xenos::REXGPU_SWIZZLE_RGBB);
  set(X::k_DXT1, {kLoadShaderIndex64bpb, F::BC1RGBAUnorm, true}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_DXT2_3, {kLoadShaderIndex128bpb, F::BC2RGBAUnorm, true}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_DXT4_5, {kLoadShaderIndex128bpb, F::BC3RGBAUnorm, true}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_24_8, {kLoadShaderIndexDepthUnorm, F::R32Float},
      {kLoadShaderIndexDepthUnorm, F::R32Float}, xenos::REXGPU_SWIZZLE_RRRR);
  set(X::k_24_8_FLOAT, {kLoadShaderIndexDepthFloat, F::R32Float},
      {kLoadShaderIndexDepthFloat, F::R32Float}, xenos::REXGPU_SWIZZLE_RRRR);
  // No 16-bit normalized formats in core WebGPU: converted to float16.
  set(X::k_16, {kLoadShaderIndexR16UNormToFloat, F::R16Float},
      {kLoadShaderIndexR16SNormToFloat, F::R16Float}, xenos::REXGPU_SWIZZLE_RRRR);
  set(X::k_16_16, {kLoadShaderIndexRG16UNormToFloat, F::RG16Float},
      {kLoadShaderIndexRG16SNormToFloat, F::RG16Float}, xenos::REXGPU_SWIZZLE_RGGG);
  set(X::k_16_16_16_16, {kLoadShaderIndexRGBA16UNormToFloat, F::RGBA16Float},
      {kLoadShaderIndexRGBA16SNormToFloat, F::RGBA16Float}, xenos::REXGPU_SWIZZLE_RGBA);
  // Float16 keeps only 11 bits of 16-bit fixed-point data, which the Kinect depth needs whole:
  // where float32 can be filtered, load raw and widen to float32 instead.
  if (command_processor_.GetProvider().GetDevice().HasFeature(
          wgpu::FeatureName::Float32Filterable)) {
    set(X::k_16, {kLoadShaderIndex16bpb, F::R32Float, false, Expand::kUNorm16},
        {kLoadShaderIndex16bpb, F::R32Float, false, Expand::kSNorm16},
        xenos::REXGPU_SWIZZLE_RRRR);
    set(X::k_16_16, {kLoadShaderIndex32bpb, F::RG32Float, false, Expand::kUNorm16},
        {kLoadShaderIndex32bpb, F::RG32Float, false, Expand::kSNorm16},
        xenos::REXGPU_SWIZZLE_RGGG);
    set(X::k_16_16_16_16, {kLoadShaderIndex64bpb, F::RGBA32Float, false, Expand::kUNorm16},
        {kLoadShaderIndex64bpb, F::RGBA32Float, false, Expand::kSNorm16},
        xenos::REXGPU_SWIZZLE_RGBA);
  }
  set(X::k_16_EXPAND, {kLoadShaderIndex16bpb, F::R16Float}, {kLoadShaderIndex16bpb, F::R16Float},
      xenos::REXGPU_SWIZZLE_RRRR);
  set(X::k_16_16_EXPAND, {kLoadShaderIndex32bpb, F::RG16Float},
      {kLoadShaderIndex32bpb, F::RG16Float}, xenos::REXGPU_SWIZZLE_RGGG);
  set(X::k_16_16_16_16_EXPAND, {kLoadShaderIndex64bpb, F::RGBA16Float},
      {kLoadShaderIndex64bpb, F::RGBA16Float}, xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_16_FLOAT, {kLoadShaderIndex16bpb, F::R16Float}, {kLoadShaderIndex16bpb, F::R16Float},
      xenos::REXGPU_SWIZZLE_RRRR);
  set(X::k_16_16_FLOAT, {kLoadShaderIndex32bpb, F::RG16Float},
      {kLoadShaderIndex32bpb, F::RG16Float}, xenos::REXGPU_SWIZZLE_RGGG);
  set(X::k_16_16_16_16_FLOAT, {kLoadShaderIndex64bpb, F::RGBA16Float},
      {kLoadShaderIndex64bpb, F::RGBA16Float}, xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_32_FLOAT, {kLoadShaderIndex32bpb, F::R32Float}, {kLoadShaderIndex32bpb, F::R32Float},
      xenos::REXGPU_SWIZZLE_RRRR);
  set(X::k_32_32_FLOAT, {kLoadShaderIndex64bpb, F::RG32Float},
      {kLoadShaderIndex64bpb, F::RG32Float}, xenos::REXGPU_SWIZZLE_RGGG);
  set(X::k_32_32_32_32_FLOAT, {kLoadShaderIndex128bpb, F::RGBA32Float},
      {kLoadShaderIndex128bpb, F::RGBA32Float}, xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_DXN, {kLoadShaderIndex128bpb, F::BC5RGUnorm, true}, none,
      xenos::REXGPU_SWIZZLE_RGGG);
  set(X::k_8_8_8_8_AS_16_16_16_16, {kLoadShaderIndex32bpb, F::RGBA8Unorm},
      {kLoadShaderIndex32bpb, F::RGBA8Snorm}, xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_DXT1_AS_16_16_16_16, {kLoadShaderIndex64bpb, F::BC1RGBAUnorm, true}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_DXT2_3_AS_16_16_16_16, {kLoadShaderIndex128bpb, F::BC2RGBAUnorm, true}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_DXT4_5_AS_16_16_16_16, {kLoadShaderIndex128bpb, F::BC3RGBAUnorm, true}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_2_10_10_10_AS_16_16_16_16, {kLoadShaderIndex32bpb, F::RGB10A2Unorm}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_10_11_11_AS_16_16_16_16, {kLoadShaderIndexR11G11B10ToRGBA16, F::RGBA16Float},
      {kLoadShaderIndexR11G11B10ToRGBA16SNorm, F::RGBA16Float}, xenos::REXGPU_SWIZZLE_RGBB);
  set(X::k_11_11_10_AS_16_16_16_16, {kLoadShaderIndexR10G11B11ToRGBA16, F::RGBA16Float},
      {kLoadShaderIndexR10G11B11ToRGBA16SNorm, F::RGBA16Float}, xenos::REXGPU_SWIZZLE_RGBB);
  set(X::k_DXT3A, {kLoadShaderIndexDXT3A, F::R8Unorm}, none, xenos::REXGPU_SWIZZLE_RRRR);
  // No 4:4:4:4 formats in WebGPU: loaded as B4G4R4A4 like Vulkan, expanded to RGBA8 in a
  // second pass.
  set(X::k_DXT3A_AS_1_1_1_1,
      {kLoadShaderIndexDXT3AAs1111ToARGB4, F::RGBA8Unorm, false, Expand::kARGB4}, none,
      xenos::REXGPU_SWIZZLE_RGBA);
  set(X::k_DXT5A, {kLoadShaderIndex64bpb, F::BC4RUnorm, true}, none,
      xenos::REXGPU_SWIZZLE_RRRR);
  set(X::k_CTX1, {kLoadShaderIndexCTX1, F::RG8Unorm}, none, xenos::REXGPU_SWIZZLE_RGGG);

  host_format_gbgr_unaligned_ = {{kLoadShaderIndexGBGR8ToRGB8, F::RGBA8Unorm}, none,
                                 xenos::REXGPU_SWIZZLE_RGBB};
  host_format_bgrg_unaligned_ = {{kLoadShaderIndexBGRG8ToRGB8, F::RGBA8Unorm}, none,
                                 xenos::REXGPU_SWIZZLE_RGBB};
  host_format_dxt1_unaligned_ = {{kLoadShaderIndexDXT1ToRGBA8, F::RGBA8Unorm}, none,
                                 xenos::REXGPU_SWIZZLE_RGBA};
  host_format_dxt23_unaligned_ = {{kLoadShaderIndexDXT3ToRGBA8, F::RGBA8Unorm}, none,
                                  xenos::REXGPU_SWIZZLE_RGBA};
  host_format_dxt45_unaligned_ = {{kLoadShaderIndexDXT5ToRGBA8, F::RGBA8Unorm}, none,
                                  xenos::REXGPU_SWIZZLE_RGBA};
  host_format_dxn_unaligned_ = {{kLoadShaderIndexDXNToRG8, F::RG8Unorm}, none,
                                xenos::REXGPU_SWIZZLE_RGGG};
  host_format_dxt5a_unaligned_ = {{kLoadShaderIndexDXT5AToR8, F::R8Unorm}, none,
                                  xenos::REXGPU_SWIZZLE_RRRR};
}

const WebGPUTextureCache::HostFormatPair& WebGPUTextureCache::GetHostFormatPair(
    TextureKey key) const {
  const HostFormatPair& host_format_pair = host_formats_[static_cast<u32>(key.format)];
  if (!host_format_pair.format_unsigned.block_compressed &&
      !host_format_pair.format_signed.block_compressed) {
    return host_format_pair;
  }
  // Compressed textures need the block size in both dimensions, and compressed 3D textures need
  // an optional feature, so those decompress; all of them do without BC support.
  const xenos::FormatInfo* format_info = xenos::FormatInfo::Get(key.format);
  if (bc_supported_ && key.dimension != xenos::DataDimension::k3D &&
      !(key.GetWidth() & (format_info->block_width - 1)) &&
      !(key.GetHeight() & (format_info->block_height - 1))) {
    return host_format_pair;
  }
  switch (key.format) {
    case xenos::TextureFormat::k_DXT1:
    case xenos::TextureFormat::k_DXT1_AS_16_16_16_16:
      return host_format_dxt1_unaligned_;
    case xenos::TextureFormat::k_DXT2_3:
    case xenos::TextureFormat::k_DXT2_3_AS_16_16_16_16:
      return host_format_dxt23_unaligned_;
    case xenos::TextureFormat::k_DXT4_5:
    case xenos::TextureFormat::k_DXT4_5_AS_16_16_16_16:
      return host_format_dxt45_unaligned_;
    case xenos::TextureFormat::k_DXN:
      return host_format_dxn_unaligned_;
    case xenos::TextureFormat::k_DXT5A:
      return host_format_dxt5a_unaligned_;
    default:
      return host_format_pair;
  }
}

bool WebGPUTextureCache::IsSignedVersionSeparateForFormat(TextureKey key) const {
  const HostFormatPair& host_format_pair = GetHostFormatPair(key);
  if (host_format_pair.format_unsigned.format == wgpu::TextureFormat::Undefined ||
      host_format_pair.format_signed.format == wgpu::TextureFormat::Undefined) {
    return false;
  }
  // No unorm/snorm view reinterpretation: different data means a different texture.
  return host_format_pair.format_unsigned.format != host_format_pair.format_signed.format ||
         host_format_pair.format_unsigned.load_shader !=
             host_format_pair.format_signed.load_shader;
}

u32 WebGPUTextureCache::GetHostFormatSwizzle(TextureKey key) const {
  return GetHostFormatPair(key).swizzle;
}

u32 WebGPUTextureCache::GetMaxHostTextureWidthHeight(xenos::DataDimension dimension) const {
  const wgpu::Limits& limits = command_processor_.GetProvider().GetLimits();
  return dimension == xenos::DataDimension::k3D ? limits.maxTextureDimension3D
                                                : limits.maxTextureDimension2D;
}

u32 WebGPUTextureCache::GetMaxHostTextureDepthOrArraySize(xenos::DataDimension dimension) const {
  const wgpu::Limits& limits = command_processor_.GetProvider().GetLimits();
  switch (dimension) {
    case xenos::DataDimension::k3D:
      return limits.maxTextureDimension3D;
    case xenos::DataDimension::kCube:
      return 6;
    default:
      return limits.maxTextureArrayLayers;
  }
}

std::unique_ptr<TextureCache::Texture> WebGPUTextureCache::CreateTexture(TextureKey key) {
  const HostFormatPair& host_format_pair = GetHostFormatPair(key);
  wgpu::TextureFormat format;
  if (host_format_pair.format_signed.format == wgpu::TextureFormat::Undefined) {
    format = host_format_pair.format_unsigned.format;
  } else if (host_format_pair.format_unsigned.format == wgpu::TextureFormat::Undefined) {
    format = host_format_pair.format_signed.format;
  } else {
    format = (IsSignedVersionSeparateForFormat(key) && key.signed_separate)
                 ? host_format_pair.format_signed.format
                 : host_format_pair.format_unsigned.format;
  }
  if (format == wgpu::TextureFormat::Undefined) {
    const u32 format_index = static_cast<u32>(key.format);
    if (!unsupported_format_logged_[format_index]) {
      unsupported_format_logged_[format_index] = true;
      REXGPU_WARN("WebGPU: texture format {} is not supported yet",
                  xenos::FormatInfo::Get(key.format)->name);
    }
    return nullptr;
  }
  const bool is_3d = key.dimension == xenos::DataDimension::k3D;
  const u32 depth_or_array_size = key.GetDepthOrArraySize();
  wgpu::TextureDescriptor descriptor{};
  descriptor.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
  descriptor.dimension = is_3d ? wgpu::TextureDimension::e3D : wgpu::TextureDimension::e2D;
  descriptor.size = {key.GetWidth(), key.GetHeight(), depth_or_array_size};
  descriptor.format = format;
  descriptor.mipLevelCount = key.mip_max_level + 1;
  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  wgpu::Texture texture = device.CreateTexture(&descriptor);
  if (!texture) {
    return nullptr;
  }
  wgpu::TextureViewDescriptor view_descriptor{};
  switch (key.dimension) {
    case xenos::DataDimension::k3D:
      view_descriptor.dimension = wgpu::TextureViewDimension::e3D;
      break;
    case xenos::DataDimension::kCube:
      view_descriptor.dimension = wgpu::TextureViewDimension::Cube;
      break;
    default:
      view_descriptor.dimension = wgpu::TextureViewDimension::e2DArray;
  }
  wgpu::TextureView view = texture.CreateView(&view_descriptor);
  const u64 memory = u64(key.GetWidth()) * key.GetHeight() * depth_or_array_size *
                     GetHostFormatBlockBytes(format) *
                     (host_format_pair.format_unsigned.block_compressed ? 1 : 16) / 16 *
                     (key.mip_max_level ? 4 : 3) / 3;
  return std::make_unique<WebGPUTexture>(*this, key, std::move(texture), std::move(view), memory);
}

wgpu::ComputePipeline WebGPUTextureCache::GetExpandPipeline() {
  if (expand_pipeline_) {
    return expand_pipeline_;
  }
  // Each row holds pitch / 4 16-bit elements at its start, widened in place of a 32-bit row.
  static const char kExpandShader[] = R"(
struct Region {
  offset : u32,
  pitch : u32,
  rows : u32,
  mode : u32,
}
@group(0) @binding(0) var<storage, read> source : array<u32>;
@group(0) @binding(1) var<storage, read_write> dest : array<u32>;
@group(0) @binding(2) var<uniform> region : Region;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id : vec3u) {
  if (id.x >= region.pitch / 4u || id.y >= region.rows) {
    return;
  }
  let row = region.offset + id.y * region.pitch;
  let source_byte = row + id.x * 2u;
  let v = (source[source_byte >> 2u] >> ((source_byte & 2u) * 8u)) & 0xFFFFu;
  var result : u32;
  if (region.mode == 1u) {
    // B4G4R4A4: B in bits 12:15, A in 0:3.
    let r = (v >> 4u) & 15u;
    let g = (v >> 8u) & 15u;
    let b = (v >> 12u) & 15u;
    let a = v & 15u;
    result = (r * 17u) | ((g * 17u) << 8u) | ((b * 17u) << 16u) | ((a * 17u) << 24u);
  } else if (region.mode == 2u) {
    result = bitcast<u32>(f32(v) / 65535.0);
  } else {
    let signed_value = f32(i32(v << 16u) >> 16u);
    result = bitcast<u32>(max(signed_value / 32767.0, -1.0));
  }
  dest[(row >> 2u) + id.x] = result;
}
)";
  const wgpu::Device& device = command_processor_.GetProvider().GetDevice();
  wgpu::ShaderSourceWGSL source{};
  source.code = kExpandShader;
  wgpu::ShaderModuleDescriptor module_descriptor{};
  module_descriptor.nextInChain = &source;
  module_descriptor.label = "xe_texture_expand";
  wgpu::ComputePipelineDescriptor descriptor{};
  descriptor.label = "xe_texture_expand";
  descriptor.compute.module = device.CreateShaderModule(&module_descriptor);
  descriptor.compute.entryPoint = "main";
  expand_pipeline_ = device.CreateComputePipeline(&descriptor);
  return expand_pipeline_;
}

wgpu::ComputePipeline WebGPUTextureCache::GetLoadPipeline(LoadShaderIndex index) {
  if (index >= kLoadShaderCount) {
    return nullptr;
  }
  if (load_pipelines_[index] || load_pipeline_failed_[index]) {
    return load_pipelines_[index];
  }
  static const std::array<LoadShaderCode, kLoadShaderCount> kCode = GetLoadShaderCode();
  const LoadShaderCode& code = kCode[index];
  if (!code.code) {
    load_pipeline_failed_[index] = true;
    REXGPU_WARN("WebGPU: no texture load shader {}", static_cast<u32>(index));
    return nullptr;
  }
  std::string error;
  load_pipelines_[index] =
      load_pipelines_pending_[index].IsStarted()
          ? load_pipelines_pending_[index].Take(command_processor_.GetProvider(), error)
          : CreatePrebuiltComputePipeline(command_processor_.GetProvider(), code.code,
                                          code.size_bytes, kLoadConstantsGroup, code.name, error);
  if (!load_pipelines_[index]) {
    load_pipeline_failed_[index] = true;
    REXGPU_ERROR("WebGPU: texture load shader {} rejected: {}", code.name, error);
  }
  return load_pipelines_[index];
}

bool WebGPUTextureCache::LoadHostTextureDataFromResidentMemory(Texture& texture, bool load_base,
                                                               bool load_mips) {
  bool result = false;
  struct Counter {
    WebGPUTextureCache& cache;
    bool& result;
    ~Counter() { ++(result ? cache.load_count_ : cache.load_failed_count_); }
  } counter{*this, result};

  WebGPUTexture& webgpu_texture = static_cast<WebGPUTexture&>(texture);
  const TextureKey texture_key = webgpu_texture.GetKey();
  const HostFormatPair& host_format_pair = GetHostFormatPair(texture_key);
  bool host_format_is_signed;
  if (IsSignedVersionSeparateForFormat(texture_key)) {
    host_format_is_signed = static_cast<bool>(texture_key.signed_separate);
  } else {
    host_format_is_signed = host_format_pair.format_unsigned.load_shader == kLoadShaderIndexUnknown;
  }
  const HostFormat& host_format =
      host_format_is_signed ? host_format_pair.format_signed : host_format_pair.format_unsigned;
  const LoadShaderIndex load_shader = host_format.load_shader;
  if (load_shader == kLoadShaderIndexUnknown) {
    return false;
  }
  wgpu::ComputePipeline pipeline = GetLoadPipeline(load_shader);
  if (!pipeline) {
    return false;
  }
  const LoadShaderInfo& load_shader_info = GetLoadShaderInfo(load_shader);
  // A 16-bit element load writes into rows laid out for the widened format, then expands.
  const bool expand = host_format.expand != Expand::kNone;
  wgpu::ComputePipeline pipeline_expand;
  if (expand) {
    pipeline_expand = GetExpandPipeline();
    if (!pipeline_expand) {
      return false;
    }
  }
  const u32 host_bytes_per_block = load_shader_info.bytes_per_host_block * (expand ? 2 : 1);

  // 10:11:11 load as 16-bit normalized, converted to float16 in a second pass.
  LoadShaderIndex load_shader_float_convert = kLoadShaderIndexUnknown;
  if (host_format.format == wgpu::TextureFormat::RGBA16Float) {
    switch (load_shader) {
      case kLoadShaderIndexR10G11B11ToRGBA16:
      case kLoadShaderIndexR11G11B10ToRGBA16:
        load_shader_float_convert = kLoadShaderIndexRGBA16UNormToFloat;
        break;
      case kLoadShaderIndexR10G11B11ToRGBA16SNorm:
      case kLoadShaderIndexR11G11B10ToRGBA16SNorm:
        load_shader_float_convert = kLoadShaderIndexRGBA16SNormToFloat;
        break;
      default:
        break;
    }
  }
  wgpu::ComputePipeline pipeline_float_convert;
  if (load_shader_float_convert != kLoadShaderIndexUnknown) {
    pipeline_float_convert = GetLoadPipeline(load_shader_float_convert);
    if (!pipeline_float_convert) {
      return false;
    }
  }

  const xenos::GuestTextureLayout& guest_layout = webgpu_texture.GetGuestLayout();
  const bool is_3d = texture_key.dimension == xenos::DataDimension::k3D;
  const bool is_3d_tiling = is_3d || webgpu_texture.IsForceLoad3DTiling();
  const u32 width = texture_key.GetWidth();
  const u32 height = texture_key.GetHeight();
  const u32 depth_or_array_size = texture_key.GetDepthOrArraySize();
  const u32 depth = is_3d ? depth_or_array_size : 1;
  const u32 array_size = is_3d ? 1 : depth_or_array_size;
  const xenos::TextureFormat guest_format = texture_key.format;
  const xenos::FormatInfo* guest_format_info = xenos::FormatInfo::Get(guest_format);
  const u32 block_width = guest_format_info->block_width;
  const u32 block_height = guest_format_info->block_height;
  const u32 bytes_per_block = guest_format_info->GetBytesPerBlock();

  const u32 level_first = load_base ? 0 : 1;
  const u32 level_last = load_mips ? texture_key.mip_max_level : 0;
  if (level_first > level_last) {
    return false;
  }
  const u32 level_packed = guest_layout.packed_level;
  const u32 level_stored_first = std::min(level_first, level_packed);
  const u32 level_stored_last = std::min(level_last, level_packed);
  // Iteration 0 is the base packed tail and 1 the mips packed tail when level 0 is packed.
  u32 loop_level_first, loop_level_last;
  if (level_packed == 0) {
    loop_level_first = static_cast<u32>(level_first != 0);
    loop_level_last = static_cast<u32>(level_last != 0);
  } else {
    loop_level_first = level_stored_first;
    loop_level_last = level_stored_last;
  }

  const u32 host_block_width = host_format.block_compressed ? block_width : 1;
  const u32 host_block_height = host_format.block_compressed ? block_height : 1;
  u32 host_x_blocks_per_thread = UINT32_C(1) << load_shader_info.guest_x_blocks_per_thread_log2;
  if (!host_format.block_compressed) {
    host_x_blocks_per_thread *= block_width;
  }
  // Buffer-to-texture copies need rows aligned to 256 bytes.
  const u32 host_x_pitch_alignment = std::lcm(
      host_x_blocks_per_thread, std::max(UINT32_C(1), 256 / host_bytes_per_block));

  u64 host_buffer_size = 0;
  struct HostLayout {
    u64 offset_bytes;
    u64 layer_size_bytes;
    u32 x_pitch_blocks;
    u32 y_pitch_blocks;
  };
  HostLayout host_layout_base{};
  // Holds mips 1 to min(level_last, level_packed), or only mip 0 when level_packed is 0.
  HostLayout host_layout_mips[xenos::kTextureMaxMips] = {};
  for (u32 loop_level = loop_level_first; loop_level <= loop_level_last; ++loop_level) {
    const bool is_base = loop_level == 0;
    const u32 level = (level_packed == 0) ? 0 : loop_level;
    HostLayout& level_host_layout = is_base ? host_layout_base : host_layout_mips[level];
    level_host_layout.offset_bytes = host_buffer_size;
    u32 level_x_extent_texels, level_y_extent_texels, level_z_extent_texels;
    if (level == level_packed) {
      // The whole packed tail loads to copy regions out of it.
      const xenos::GuestTextureLayout::Level& guest_layout_packed =
          is_base ? guest_layout.base : guest_layout.mips[level];
      level_x_extent_texels = guest_layout_packed.x_extent_blocks * block_width;
      level_y_extent_texels = guest_layout_packed.y_extent_blocks * block_height;
      level_z_extent_texels = guest_layout_packed.z_extent;
    } else {
      level_x_extent_texels = std::max(width >> level, UINT32_C(1));
      level_y_extent_texels = std::max(height >> level, UINT32_C(1));
      level_z_extent_texels = std::max(depth >> level, UINT32_C(1));
    }
    level_host_layout.x_pitch_blocks =
        rex::RoundUpNonZero((level_x_extent_texels + (host_block_width - 1)) / host_block_width,
                            host_x_pitch_alignment);
    level_host_layout.y_pitch_blocks =
        (level_y_extent_texels + (host_block_height - 1)) / host_block_height;
    level_host_layout.layer_size_bytes = u64(host_bytes_per_block) *
                                         level_host_layout.x_pitch_blocks *
                                         level_host_layout.y_pitch_blocks * level_z_extent_texels;
    host_buffer_size += level_host_layout.layer_size_bytes * array_size;
  }
  if (!host_buffer_size) {
    return false;
  }

  const WebGPUProvider& provider = command_processor_.GetProvider();
  const wgpu::Device& device = provider.GetDevice();
  auto create_scratch = [&](size_t slot) -> wgpu::Buffer {
    wgpu::Buffer& buffer = load_scratch_buffers_[slot];
    if (!buffer || buffer.GetSize() < host_buffer_size) {
      wgpu::BufferDescriptor descriptor{};
      descriptor.label = "xe_texture_load";
      descriptor.size = std::max(std::bit_ceil(u64(host_buffer_size)), UINT64_C(1) << 20);
      descriptor.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc;
      buffer = device.CreateBuffer(&descriptor);
    }
    return buffer;
  };
  wgpu::Buffer scratch = create_scratch(0);
  if (!scratch) {
    return false;
  }

  // Aligned because a partially provided vector reads as zero and breaks small linear textures.
  const u64 source_length_alignment =
      std::max(UINT64_C(4), UINT64_C(1) << load_shader_info.source_bpe_log2);
  auto make_source_group = [&](u32 start, u32 size) -> wgpu::BindGroup {
    const u64 range = rex::RoundUpPow2(u64(size), source_length_alignment);
    if (!size || range > u64(SharedMemory::kBufferSize) - start) {
      return nullptr;
    }
    wgpu::BindGroupEntry entry{};
    entry.binding = 0;
    entry.buffer = webgpu_shared_memory_.GetBuffer();
    entry.offset = start;
    entry.size = range;
    wgpu::BindGroupDescriptor descriptor{};
    descriptor.layout = provider.GetBindGroupLayout(pipeline, 1);
    descriptor.entryCount = 1;
    descriptor.entries = &entry;
    return provider.CreateBindGroupCached(descriptor);
  };
  wgpu::BindGroup source_base_group, source_mips_group;
  if (level_first == 0) {
    source_base_group =
        make_source_group(texture_key.base_page << 12, webgpu_texture.GetGuestBaseSize());
    if (!source_base_group) {
      return false;
    }
  }
  if (level_last != 0) {
    source_mips_group =
        make_source_group(texture_key.mip_page << 12, webgpu_texture.GetGuestMipsSize());
    if (!source_mips_group) {
      return false;
    }
  }
  auto make_buffer_group = [&](const wgpu::ComputePipeline& for_pipeline, u32 group,
                               const wgpu::Buffer& buffer) {
    wgpu::BindGroupEntry entry{};
    entry.binding = 0;
    entry.buffer = buffer;
    entry.size = host_buffer_size;
    wgpu::BindGroupDescriptor descriptor{};
    descriptor.layout = provider.GetBindGroupLayout(for_pipeline, group);
    descriptor.entryCount = 1;
    descriptor.entries = &entry;
    return provider.CreateBindGroupCached(descriptor);
  };
  auto make_constants_group = [&](const wgpu::ComputePipeline& for_pipeline,
                                  const LoadConstants& constants) -> wgpu::BindGroup {
    // As a uniform block the constants round up to a 16-byte multiple (std140).
    std::array<u8, rex::RoundUpPow2(sizeof(LoadConstants), size_t(16))> padded{};
    std::memcpy(padded.data(), &constants, sizeof(constants));
    wgpu::Buffer buffer;
    u32 offset;
    if (!command_processor_.AllocateStableUniform(padded.data(), u32(padded.size()), buffer,
                                                     offset)) {
      return nullptr;
    }
    wgpu::BindGroupEntry entry{};
    entry.binding = 0;
    entry.buffer = buffer;
    entry.offset = offset;
    entry.size = padded.size();
    wgpu::BindGroupDescriptor descriptor{};
    descriptor.layout = provider.GetBindGroupLayout(for_pipeline, kLoadConstantsGroup);
    descriptor.entryCount = 1;
    descriptor.entries = &entry;
    return provider.CreateBindGroupCached(descriptor);
  };
  auto get_level_size = [&](bool is_base, u32 level, u32& level_width, u32& level_height,
                            u32& level_depth) {
    const xenos::GuestTextureLayout::Level& level_guest_layout =
        is_base ? guest_layout.base : guest_layout.mips[level];
    if (level == level_packed) {
      // The packed mip tail holds other levels at other offsets, so the extents load.
      level_width = level_guest_layout.x_extent_blocks * block_width;
      level_height = level_guest_layout.y_extent_blocks * block_height;
      level_depth = level_guest_layout.z_extent;
    } else {
      level_width = std::max(width >> level, UINT32_C(1));
      level_height = std::max(height >> level, UINT32_C(1));
      level_depth = std::max(depth >> level, UINT32_C(1));
    }
  };

  // Uniform allocation may move to a new constants page, which can end the render pass; the
  // encoder is taken after every allocation.
  struct Dispatch {
    wgpu::BindGroup source;
    wgpu::BindGroup constants;
    u32 group_count_x, group_count_y, group_count_z;
  };
  std::vector<Dispatch> dispatches;
  LoadConstants load_constants{};
  load_constants.is_tiled_3d_endian_scale =
      static_cast<u32>(texture_key.tiled) | (static_cast<u32>(is_3d_tiling) << 1) |
      (static_cast<u32>(texture_key.endianness) << 2) | (UINT32_C(1) << 4) | (UINT32_C(1) << 7);
  const u32 guest_x_blocks_per_group_log2 = load_shader_info.GetGuestXBlocksPerGroupLog2();
  for (u32 loop_level = loop_level_first; loop_level <= loop_level_last; ++loop_level) {
    const bool is_base = loop_level == 0;
    const u32 level = (level_packed == 0) ? 0 : loop_level;
    load_constants.guest_offset = is_base ? 0 : guest_layout.mip_offsets_bytes[level];
    const xenos::GuestTextureLayout::Level& level_guest_layout =
        is_base ? guest_layout.base : guest_layout.mips[level];
    u32 level_guest_pitch = level_guest_layout.row_pitch_bytes;
    if (texture_key.tiled) {
      // Shaders expect pitch in blocks for tiled textures.
      level_guest_pitch /= bytes_per_block;
    }
    load_constants.guest_pitch_aligned = level_guest_pitch;
    load_constants.guest_z_stride_block_rows_aligned = level_guest_layout.z_layer_stride_block_rows;
    u32 level_width, level_height, level_depth;
    get_level_size(is_base, level, level_width, level_height, level_depth);
    load_constants.size_blocks[0] = (level_width + (block_width - 1)) / block_width;
    load_constants.size_blocks[1] = (level_height + (block_height - 1)) / block_height;
    load_constants.size_blocks[2] = level_depth;
    load_constants.height_texels = level_height;
    const u32 group_count_x =
        (load_constants.size_blocks[0] + ((UINT32_C(1) << guest_x_blocks_per_group_log2) - 1)) >>
        guest_x_blocks_per_group_log2;
    const u32 group_count_y =
        (load_constants.size_blocks[1] + ((UINT32_C(1) << kLoadGuestYBlocksPerGroupLog2) - 1)) >>
        kLoadGuestYBlocksPerGroupLog2;
    const HostLayout& level_host_layout = is_base ? host_layout_base : host_layout_mips[level];
    load_constants.host_offset = static_cast<u32>(level_host_layout.offset_bytes);
    load_constants.host_pitch =
        host_bytes_per_block * level_host_layout.x_pitch_blocks;
    for (u32 layer = 0; layer < array_size; ++layer) {
      Dispatch& dispatch = dispatches.emplace_back();
      dispatch.source = is_base ? source_base_group : source_mips_group;
      dispatch.constants = make_constants_group(pipeline, load_constants);
      if (!dispatch.constants) {
        return false;
      }
      dispatch.group_count_x = group_count_x;
      dispatch.group_count_y = group_count_y;
      dispatch.group_count_z = load_constants.size_blocks[2];
      load_constants.guest_offset += level_guest_layout.array_layer_stride_bytes;
      load_constants.host_offset += static_cast<u32>(level_host_layout.layer_size_bytes);
    }
  }

  wgpu::Buffer copy_source = scratch;
  std::vector<Dispatch> convert_dispatches;
  wgpu::Buffer converted;
  if (pipeline_float_convert) {
    // A separate destination: one dispatch cannot read and write the same buffer.
    converted = create_scratch(1);
    if (!converted) {
      return false;
    }
    const LoadShaderInfo& convert_info = GetLoadShaderInfo(load_shader_float_convert);
    wgpu::BindGroup convert_source = make_buffer_group(pipeline_float_convert, 1, scratch);
    LoadConstants convert_constants{};
    // Linear source and destination with the same layout, 1x1 scaling.
    convert_constants.is_tiled_3d_endian_scale =
        (static_cast<u32>(is_3d) << 1) | (UINT32_C(1) << 4) | (UINT32_C(1) << 7);
    const u32 convert_x_blocks_per_group_log2 = convert_info.GetGuestXBlocksPerGroupLog2();
    for (u32 loop_level = loop_level_first; loop_level <= loop_level_last; ++loop_level) {
      const bool is_base = loop_level == 0;
      const u32 level = (level_packed == 0) ? 0 : loop_level;
      u32 level_width, level_height, level_depth;
      get_level_size(is_base, level, level_width, level_height, level_depth);
      convert_constants.size_blocks[0] = (level_width + (block_width - 1)) / block_width;
      convert_constants.size_blocks[1] = (level_height + (block_height - 1)) / block_height;
      convert_constants.size_blocks[2] = level_depth;
      convert_constants.height_texels = level_height;
      const HostLayout& level_host_layout = is_base ? host_layout_base : host_layout_mips[level];
      convert_constants.guest_offset = static_cast<u32>(level_host_layout.offset_bytes);
      convert_constants.guest_pitch_aligned =
          convert_info.bytes_per_host_block * level_host_layout.x_pitch_blocks;
      convert_constants.guest_z_stride_block_rows_aligned = level_host_layout.y_pitch_blocks;
      convert_constants.host_offset = static_cast<u32>(level_host_layout.offset_bytes);
      convert_constants.host_pitch = convert_constants.guest_pitch_aligned;
      for (u32 layer = 0; layer < array_size; ++layer) {
        Dispatch& dispatch = convert_dispatches.emplace_back();
        dispatch.source = convert_source;
        dispatch.constants = make_constants_group(pipeline_float_convert, convert_constants);
        if (!dispatch.constants) {
          return false;
        }
        dispatch.group_count_x =
            (convert_constants.size_blocks[0] +
             ((UINT32_C(1) << convert_x_blocks_per_group_log2) - 1)) >>
            convert_x_blocks_per_group_log2;
        dispatch.group_count_y =
            (convert_constants.size_blocks[1] +
             ((UINT32_C(1) << kLoadGuestYBlocksPerGroupLog2) - 1)) >>
            kLoadGuestYBlocksPerGroupLog2;
        dispatch.group_count_z = convert_constants.size_blocks[2];
        convert_constants.guest_offset += static_cast<u32>(level_host_layout.layer_size_bytes);
        convert_constants.host_offset += static_cast<u32>(level_host_layout.layer_size_bytes);
      }
    }
    copy_source = converted;
  }

  // Expand regions: every level and layer, whole rows of the RGBA8 pitch.
  std::vector<std::pair<wgpu::BindGroup, std::array<u32, 2>>> expand_dispatches;
  if (expand) {
    converted = create_scratch(2);
    if (!converted) {
      return false;
    }
    for (u32 loop_level = loop_level_first; loop_level <= loop_level_last; ++loop_level) {
      const bool is_base = loop_level == 0;
      const u32 level = (level_packed == 0) ? 0 : loop_level;
      const HostLayout& level_host_layout = is_base ? host_layout_base : host_layout_mips[level];
      const u32 pitch_bytes = host_bytes_per_block * level_host_layout.x_pitch_blocks;
      const u32 rows = static_cast<u32>(level_host_layout.layer_size_bytes / pitch_bytes);
      for (u32 layer = 0; layer < array_size; ++layer) {
        const u32 region[4] = {
            static_cast<u32>(level_host_layout.offset_bytes +
                             level_host_layout.layer_size_bytes * layer),
            pitch_bytes, rows, static_cast<u32>(host_format.expand)};
        wgpu::Buffer uniform_buffer;
        u32 uniform_offset;
        if (!command_processor_.AllocateStableUniform(region, sizeof(region), uniform_buffer,
                                                         uniform_offset)) {
          return false;
        }
        wgpu::BindGroupEntry entries[3] = {};
        entries[0].binding = 0;
        entries[0].buffer = scratch;
        entries[0].size = host_buffer_size;
        entries[1].binding = 1;
        entries[1].buffer = converted;
        entries[1].size = host_buffer_size;
        entries[2].binding = 2;
        entries[2].buffer = uniform_buffer;
        entries[2].offset = uniform_offset;
        entries[2].size = sizeof(region);
        wgpu::BindGroupDescriptor descriptor{};
        descriptor.layout = provider.GetBindGroupLayout(pipeline_expand, 0);
        descriptor.entryCount = 3;
        descriptor.entries = entries;
        expand_dispatches.push_back(
            {provider.CreateBindGroupCached(descriptor), {(pitch_bytes / 4 + 63) / 64, rows}});
      }
    }
    copy_source = converted;
  }

  const wgpu::CommandEncoder& encoder = command_processor_.GetCommandEncoder();
  {
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, make_buffer_group(pipeline, 0, scratch));
    for (const Dispatch& dispatch : dispatches) {
      pass.SetBindGroup(1, dispatch.source);
      pass.SetBindGroup(kLoadConstantsGroup, dispatch.constants);
      pass.DispatchWorkgroups(dispatch.group_count_x, dispatch.group_count_y,
                              dispatch.group_count_z);
    }
    if (pipeline_expand) {
      pass.SetPipeline(pipeline_expand);
      for (const auto& [group, counts] : expand_dispatches) {
        pass.SetBindGroup(0, group);
        pass.DispatchWorkgroups(counts[0], counts[1], 1);
      }
    }
    if (pipeline_float_convert) {
      pass.SetPipeline(pipeline_float_convert);
      pass.SetBindGroup(0, make_buffer_group(pipeline_float_convert, 0, converted));
      for (const Dispatch& dispatch : convert_dispatches) {
        pass.SetBindGroup(1, dispatch.source);
        pass.SetBindGroup(kLoadConstantsGroup, dispatch.constants);
        pass.DispatchWorkgroups(dispatch.group_count_x, dispatch.group_count_y,
                                dispatch.group_count_z);
      }
    }
    pass.End();
  }

  for (u32 level = level_first; level <= level_last; ++level) {
    const HostLayout& level_host_layout =
        level != 0 ? host_layout_mips[std::min(level, level_packed)] : host_layout_base;
    u64 offset = level_host_layout.offset_bytes;
    if (level >= level_packed) {
      u32 level_offset_blocks_x, level_offset_blocks_y, level_offset_z;
      xenos::GetPackedMipOffset(width, height, depth, guest_format, level, level_offset_blocks_x,
                                level_offset_blocks_y, level_offset_z);
      u32 level_offset_host_blocks_x = level_offset_blocks_x;
      u32 level_offset_host_blocks_y = level_offset_blocks_y;
      if (!host_format.block_compressed) {
        level_offset_host_blocks_x *= block_width;
        level_offset_host_blocks_y *= block_height;
      }
      offset += u64(host_bytes_per_block) *
                (level_offset_host_blocks_x +
                 u64(level_host_layout.x_pitch_blocks) *
                     (level_offset_host_blocks_y +
                      u64(level_host_layout.y_pitch_blocks) * level_offset_z));
    }
    wgpu::TexelCopyBufferInfo source{};
    source.buffer = copy_source;
    source.layout.offset = offset;
    source.layout.bytesPerRow = host_bytes_per_block *
                                level_host_layout.x_pitch_blocks;
    source.layout.rowsPerImage = level_host_layout.y_pitch_blocks;
    wgpu::TexelCopyTextureInfo destination{};
    destination.texture = webgpu_texture.GetTexture();
    destination.mipLevel = level;
    u32 copy_width = std::max(width >> level, UINT32_C(1));
    u32 copy_height = std::max(height >> level, UINT32_C(1));
    if (host_format.block_compressed) {
      // Compressed copies cover whole blocks (the physical size of small mips).
      copy_width = rex::RoundUpNonZero(copy_width, host_block_width);
      copy_height = rex::RoundUpNonZero(copy_height, host_block_height);
    }
    wgpu::Extent3D copy_size{copy_width, copy_height,
                             is_3d ? std::max(depth >> level, UINT32_C(1)) : array_size};
    encoder.CopyBufferToTexture(&source, &destination, &copy_size);
  }
  result = true;
  return true;
}

void WebGPUTextureCache::RequestTextures(u32 used_texture_mask) {
  TextureCache::RequestTextures(used_texture_mask);
  u32 textures_remaining = used_texture_mask;
  u32 index;
  while (rex::bit_scan_forward(textures_remaining, &index)) {
    textures_remaining &= ~(UINT32_C(1) << index);
    const TextureBinding* binding = GetValidTextureBinding(index);
    if (!binding) {
      continue;
    }
    if (binding->texture) {
      binding->texture->MarkAsUsed();
    }
    if (binding->texture_signed) {
      binding->texture_signed->MarkAsUsed();
    }
  }
}

wgpu::TextureView WebGPUTextureCache::GetActiveBindingView(u32 fetch_constant_index,
                                                           xenos::FetchOpDimension dimension,
                                                           bool is_signed) {
  const TextureBinding* binding = GetValidTextureBinding(fetch_constant_index);
  if (!binding) {
    return nullptr;
  }
  // Each texture has one view of its own dimension; 3D textures fetched as 2D are not supported.
  switch (dimension) {
    case xenos::FetchOpDimension::k1D:
    case xenos::FetchOpDimension::k2D:
      if (binding->key.dimension != xenos::DataDimension::k1D &&
          binding->key.dimension != xenos::DataDimension::k2DOrStacked) {
        return nullptr;
      }
      break;
    case xenos::FetchOpDimension::k3DOrStacked:
      if (binding->key.dimension != xenos::DataDimension::k3D) {
        return nullptr;
      }
      break;
    case xenos::FetchOpDimension::kCube:
      if (binding->key.dimension != xenos::DataDimension::kCube) {
        return nullptr;
      }
      break;
    default:
      return nullptr;
  }
  const HostFormatPair& host_format_pair = GetHostFormatPair(binding->key);
  Texture* texture;
  if (is_signed) {
    if (host_format_pair.format_signed.format == wgpu::TextureFormat::Undefined) {
      return nullptr;
    }
    texture = IsSignedVersionSeparateForFormat(binding->key) ? binding->texture_signed
                                                              : binding->texture;
  } else {
    if (host_format_pair.format_unsigned.format == wgpu::TextureFormat::Undefined) {
      return nullptr;
    }
    texture = binding->texture;
  }
  return texture ? static_cast<WebGPUTexture*>(texture)->GetView() : nullptr;
}

wgpu::TextureView WebGPUTextureCache::RequestSwapTexture(u32& width_out, u32& height_out,
                                                         xenos::TextureFormat& format_out,
                                                         u32& host_swizzle_out) {
  const xenos::TextureFetch fetch = GetRegisterFile().GetTextureFetch(0);
  TextureKey key;
  GetTextureKeyFromFetchConstant(fetch, key, nullptr);
  if (!key.is_valid || key.base_page == 0 || key.dimension != xenos::DataDimension::k2DOrStacked) {
    return nullptr;
  }
  auto* texture = static_cast<WebGPUTexture*>(FindOrCreateTexture(key));
  if (!texture || !LoadTextureData(*texture)) {
    return nullptr;
  }
  texture->MarkAsUsed();
  host_swizzle_out = GuestToHostSwizzle(fetch.swizzle, GetHostFormatSwizzle(key));
  width_out = key.GetWidth();
  height_out = key.GetHeight();
  format_out = key.format;
  return texture->GetView();
}

WebGPUTextureCache::SamplerParameters WebGPUTextureCache::GetSamplerParameters(
    const SPIRVShader::SamplerBinding& binding) const {
  const xenos::TextureFetch fetch = GetRegisterFile().GetTextureFetch(binding.fetch_constant);
  SamplerParameters parameters;
  xenos::ClampMode clamp_x, clamp_y, clamp_z;
  xenos::GetClampModesForDimension(fetch, clamp_x, clamp_y, clamp_z);
  // WebGPU has repeat, mirrored repeat and clamp to edge only (no border, no mirror once).
  auto normalize = [](xenos::ClampMode mode) {
    switch (mode) {
      case xenos::ClampMode::kRepeat:
      case xenos::ClampMode::kMirroredRepeat:
        return mode;
      case xenos::ClampMode::kMirrorClampToEdge:
      case xenos::ClampMode::kMirrorClampToHalfway:
      case xenos::ClampMode::kMirrorClampToBorder:
        return xenos::ClampMode::kMirroredRepeat;
      default:
        return xenos::ClampMode::kClampToEdge;
    }
  };
  parameters.clamp_x = normalize(clamp_x);
  parameters.clamp_y = normalize(clamp_y);
  parameters.clamp_z = normalize(clamp_z);
  const xenos::TextureFilter mag_filter =
      binding.mag_filter == xenos::TextureFilter::kUseFetchConst ? fetch.mag_filter
                                                                 : binding.mag_filter;
  parameters.mag_linear = mag_filter == xenos::TextureFilter::kLinear;
  const xenos::TextureFilter min_filter =
      binding.min_filter == xenos::TextureFilter::kUseFetchConst ? fetch.min_filter
                                                                 : binding.min_filter;
  parameters.min_linear = min_filter == xenos::TextureFilter::kLinear;
  const xenos::TextureFilter mip_filter =
      binding.mip_filter == xenos::TextureFilter::kUseFetchConst ? fetch.mip_filter
                                                                 : binding.mip_filter;
  parameters.mip_linear = mip_filter == xenos::TextureFilter::kLinear;
  xenos::AnisoFilter aniso_filter = binding.aniso_filter == xenos::AnisoFilter::kUseFetchConst
                                        ? fetch.aniso_filter
                                        : binding.aniso_filter;
  aniso_filter = std::min(aniso_filter, xenos::AnisoFilter::kMax161);
  parameters.mip_base_map = mip_filter == xenos::TextureFilter::kBaseMap;
  u32 mip_min_level, mip_max_level;
  xenos::GetSubresourcesFromFetchConstant(fetch, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          &mip_min_level, &mip_max_level);
  parameters.mip_min_level = mip_min_level;
  if (aniso_filter != xenos::AnisoFilter::kDisabled) {
    // Anisotropic filtering forces linear min, mag and mip filters.
    parameters.mag_linear = 1;
    parameters.min_linear = 1;
    parameters.mip_linear = 1;
  }
  parameters.aniso_filter = aniso_filter;
  return parameters;
}

wgpu::Sampler WebGPUTextureCache::UseSampler(SamplerParameters parameters) {
  auto it = samplers_.find(parameters.value);
  if (it != samplers_.end()) {
    return it->second;
  }
  auto address_mode = [](xenos::ClampMode mode) {
    switch (mode) {
      case xenos::ClampMode::kRepeat:
        return wgpu::AddressMode::Repeat;
      case xenos::ClampMode::kMirroredRepeat:
        return wgpu::AddressMode::MirrorRepeat;
      default:
        return wgpu::AddressMode::ClampToEdge;
    }
  };
  wgpu::SamplerDescriptor descriptor{};
  descriptor.addressModeU = address_mode(parameters.clamp_x);
  descriptor.addressModeV = address_mode(parameters.clamp_y);
  descriptor.addressModeW = address_mode(parameters.clamp_z);
  descriptor.magFilter =
      parameters.mag_linear ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
  descriptor.minFilter =
      parameters.min_linear ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
  descriptor.mipmapFilter =
      parameters.mip_linear ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
  // LOD biasing is performed in shaders.
  descriptor.lodMinClamp = static_cast<float>(parameters.mip_min_level);
  descriptor.lodMaxClamp =
      parameters.mip_base_map ? descriptor.lodMinClamp + 0.25f : 32.0f;
  if (parameters.aniso_filter != xenos::AnisoFilter::kDisabled) {
    descriptor.maxAnisotropy = static_cast<u16>(
        UINT32_C(1) << (static_cast<u32>(parameters.aniso_filter) -
                        static_cast<u32>(xenos::AnisoFilter::kMax11)));
  }
  wgpu::Sampler sampler = command_processor_.GetProvider().GetDevice().CreateSampler(&descriptor);
  samplers_.emplace(parameters.value, sampler);
  return sampler;
}

}  // namespace rex::gpu::webgpu
