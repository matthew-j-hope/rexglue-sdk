/**
 * @file        gpu/xenos/webgpu/webgpu_texture_cache.h
 * @brief       WebGPU texture cache: guest textures untiled from the shared memory
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <array>
#include <memory>
#include <unordered_map>

#include <webgpu/webgpu_cpp.h>

#include "gpu/xenos/pipeline/shader/spirv.h"
#include "gpu/xenos/pipeline/texture/cache.h"
#include "gpu/xenos/webgpu/webgpu_spirv_util.h"

namespace rex::gpu::webgpu {

class WebGPUCommandProcessor;
class WebGPUSharedMemory;

/**
 * Textures are loaded by the prebuilt Vulkan texture load compute shaders (push constants moved
 * to a uniform buffer) into a scratch buffer, then copied into the texture.
 *
 * WebGPU differs from Vulkan in ways that shape this cache:
 * - no view component swizzles: the shaders swizzle (`write_texture_swizzles`), so every texture
 *   has one view;
 * - views cannot reinterpret unorm as snorm: signed versions with a different host format or load
 *   shader are separate textures;
 * - no packed 16-bit, 4:2:2 or 16-bit normalized formats: they load as RGBA8 or 16-bit floats;
 * - no border colors: border clamping becomes clamping to the edge;
 * - buffer-to-texture copies need rows aligned to 256 bytes, so the host pitch is padded.
 * 3D textures fetched as 2D, the scaled resolve and 1_5_5_5, 6_5_5 are not supported yet;
 * they read as the placeholder. DXT3A as 1_1_1_1 loads as 4:4:4:4 and is expanded to RGBA8;
 * 16-bit fixed-point textures load raw and are expanded to float32 (with float32-filterable).
 */
class WebGPUTextureCache final : public TextureCache {
 public:
  union SamplerParameters {
    u32 value;
    struct {
      xenos::ClampMode clamp_x : 3;
      xenos::ClampMode clamp_y : 3;
      xenos::ClampMode clamp_z : 3;
      u32 mag_linear : 1;
      u32 min_linear : 1;
      u32 mip_linear : 1;
      xenos::AnisoFilter aniso_filter : 3;
      u32 mip_min_level : 4;
      u32 mip_base_map : 1; /**< True when fetching is limited to mip_min_level. */
    };
    SamplerParameters() : value(0) {}
  };

  WebGPUTextureCache(WebGPUCommandProcessor& command_processor,
                     const xenos::RegisterFile& register_file, const XenosSettings& settings,
                     WebGPUSharedMemory& shared_memory);
  ~WebGPUTextureCache();

  bool Initialize();

  void RequestTextures(u32 used_texture_mask) override;

  /** @return The view for a shader binding, or null to bind the placeholder. */
  wgpu::TextureView GetActiveBindingView(u32 fetch_constant_index,
                                         xenos::FetchOpDimension dimension, bool is_signed);
  /**
   * Loads the texture of fetch constant 0, the front buffer of a swap.
   *
   * @param host_swizzle_out Swizzle for the shader reading it, as the view has none.
   * @return Its 2D array view, or null.
   */
  wgpu::TextureView RequestSwapTexture(u32& width_out, u32& height_out,
                                       xenos::TextureFormat& format_out, u32& host_swizzle_out);
  SamplerParameters GetSamplerParameters(const SPIRVShader::SamplerBinding& binding) const;
  wgpu::Sampler UseSampler(SamplerParameters parameters);

  u64 GetLoadCount() const { return load_count_; }
  u64 GetLoadFailedCount() const { return load_failed_count_; }

 protected:
  bool IsSignedVersionSeparateForFormat(TextureKey key) const override;
  u32 GetHostFormatSwizzle(TextureKey key) const override;
  u32 GetMaxHostTextureWidthHeight(xenos::DataDimension dimension) const override;
  u32 GetMaxHostTextureDepthOrArraySize(xenos::DataDimension dimension) const override;
  std::unique_ptr<Texture> CreateTexture(TextureKey key) override;
  bool LoadHostTextureDataFromResidentMemory(Texture& texture, bool load_base,
                                             bool load_mips) override;

 private:
  /** A second pass widening each 16-bit element of the loaded data to 32 bits. */
  enum class Expand : u8 {
    kNone,
    /** B4G4R4A4 (the DXT3A as 1_1_1_1 load) to RGBA8. */
    kARGB4,
    /** 16-bit unorm to float32: float16 would lose the low bits (Kinect depth). */
    kUNorm16,
    kSNorm16,
  };
  struct HostFormat {
    LoadShaderIndex load_shader = kLoadShaderIndexUnknown;
    wgpu::TextureFormat format = wgpu::TextureFormat::Undefined;
    /** True when kept compressed with the guest block size. */
    bool block_compressed = false;
    Expand expand = Expand::kNone;
  };
  struct HostFormatPair {
    HostFormat format_unsigned;
    HostFormat format_signed;
    /** Maps Xenos swizzle components to host format components. */
    u32 swizzle = 0;
  };

  class WebGPUTexture final : public Texture {
   public:
    WebGPUTexture(WebGPUTextureCache& texture_cache, const TextureKey& key, wgpu::Texture texture,
                  wgpu::TextureView view, u64 host_memory_usage);
    const wgpu::Texture& GetTexture() const { return texture_; }
    const wgpu::TextureView& GetView() const { return view_; }

   private:
    wgpu::Texture texture_;
    wgpu::TextureView view_;
  };

  struct LoadShaderCode {
    const u32* code = nullptr;
    size_t size_bytes = 0;
    const char* name = nullptr;
  };
  static std::array<LoadShaderCode, kLoadShaderCount> GetLoadShaderCode();

  /** Widens rows of 16-bit elements to 32 bits (see Expand). */
  wgpu::ComputePipeline GetExpandPipeline();
  void InitializeHostFormats();
  const HostFormatPair& GetHostFormatPair(TextureKey key) const;
  /** Null if the shader is unavailable or rejected. */
  wgpu::ComputePipeline GetLoadPipeline(LoadShaderIndex index);

  WebGPUCommandProcessor& command_processor_;
  WebGPUSharedMemory& webgpu_shared_memory_;

  std::array<HostFormatPair, 64> host_formats_{};
  HostFormatPair host_format_gbgr_unaligned_;
  HostFormatPair host_format_bgrg_unaligned_;
  HostFormatPair host_format_dxt1_unaligned_;
  HostFormatPair host_format_dxt23_unaligned_;
  HostFormatPair host_format_dxt45_unaligned_;
  HostFormatPair host_format_dxn_unaligned_;
  HostFormatPair host_format_dxt5a_unaligned_;
  /** Without texture-compression-bc (most phone GPUs) every compressed texture decompresses. */
  bool bc_supported_ = false;

  std::array<wgpu::ComputePipeline, kLoadShaderCount> load_pipelines_{};
  wgpu::ComputePipeline expand_pipeline_;
  // Scratch buffers of texture loads (load, float conversion, expansion), reused and grown:
  // commands run in queue order, and Dawn would zero-fill every new buffer.
  std::array<wgpu::Buffer, 3> load_scratch_buffers_;
  std::array<bool, kLoadShaderCount> load_pipeline_failed_{};
  // Started by Initialize, taken by GetLoadPipeline.
  std::array<PendingComputePipeline, kLoadShaderCount> load_pipelines_pending_{};

  std::unordered_map<u32, wgpu::Sampler> samplers_;

  std::array<bool, 64> unsupported_format_logged_{};
  u64 load_count_ = 0;
  u64 load_failed_count_ = 0;
};

}  // namespace rex::gpu::webgpu
