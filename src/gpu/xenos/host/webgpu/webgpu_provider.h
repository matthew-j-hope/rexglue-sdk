/**
 * @file        gpu/xenos/host/webgpu/webgpu_provider.h
 * @brief       WebGPU instance, adapter and device of the WebGPU driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include "gpu/xenos/host/graphics_provider.h"
#include "gpu/xenos/host/webgpu/webgpu_settings.h"

namespace rex::gpu::webgpu {

/**
 * Owns the WebGPU instance and one device. The device is created with implicit device
 * synchronization where the implementation offers it (Dawn), so the command processor thread and
 * the present thread can both record and submit.
 */
class WebGPUProvider final : public GraphicsProvider {
  struct Key {};

 public:
  explicit WebGPUProvider(Key, const WebGPUSettings& settings) : settings_(settings) {}
  ~WebGPUProvider() override;

  /**
   * Creates the instance, picks an adapter and creates the device.
   *
   * @param with_presentation True when a presenter will be created.
   * @param settings The driver settings, which outlive the provider.
   * @return The provider, or null when no adapter or device is available.
   */
  static std::unique_ptr<WebGPUProvider> Create(bool with_presentation,
                                                const WebGPUSettings& settings);

  std::unique_ptr<Presenter> CreatePresenter(
      const XenosGraphicsDriverBase& driver,
      Presenter::HostGPULossCallback host_gpu_loss_callback) override;
  std::unique_ptr<OverlayDrawer> CreateImmediateDrawer() override;

  /**
   * Creates the instance, adapter and device unless done. Native builds do it in Create; in the
   * browser it must run on the thread that uses the device (the command processor's).
   */
  bool InitializeDevice();

  const wgpu::Instance& GetInstance() const { return instance_; }
  const wgpu::Adapter& GetAdapter() const { return adapter_; }
  const wgpu::Device& GetDevice() const { return device_; }
  const wgpu::Queue& GetQueue() const { return queue_; }
  const wgpu::Limits& GetLimits() const { return limits_; }
  const WebGPUSettings& GetSettings() const { return settings_; }
  bool IsDeviceLost() const { return lost_state_.lost.load(std::memory_order_acquire); }
  /** What the device-lost callback sees. */
  struct LostState {
    std::atomic<bool> lost{false};
    // Set before the provider destroys the device itself: that loss is not reported.
    std::atomic<bool> shutting_down{false};
  };

  /**
   * Waits for a future of a WaitAnyOnly callback.
   *
   * @return True when it completed within the timeout.
   */
  bool Wait(const wgpu::Future& future, u64 timeout_ns = UINT64_MAX) const;

  /**
   * Waits until the GPU has finished all work submitted to the queue so far.
   *
   * @return True on success, false on a lost device or an error.
   */
  bool WaitForIdle() const;

  /**
   * Compiles a WGSL module, logging the compilation messages on failure.
   *
   * @param label Name for messages and debuggers.
   */
  wgpu::ShaderModule CreateWGSLModule(const char* label, const char* source) const;

  /**
   * Creates a shader module for SPIR-V: from the WGSL cache when it holds the SPIR-V's hash,
   * otherwise from the SPIR-V itself unless gpu.webgpu.wgsl_only is set (browsers take WGSL only).
   * Writes the SPIR-V to gpu.webgpu.spirv_dump when set.
   *
   * @param allow_non_uniform_derivatives For SPIR-V input: let derivatives (texture LOD) appear in
   *        control flow WGSL cannot prove uniform. The WGSL cache carries the same directive.
   * @param cache_key The module's key in the WGSL cache and the dump, or 0 for the SPIR-V's hash.
   *        Translated guest shaders need their own key: the same translation gives different
   *        (equivalent) SPIR-V bytes on different compilers, because C++ leaves the order of
   *        evaluating function arguments, and so of emitting nested instructions, unspecified.
   * In the browser with Tint (REX_TINT_WEB), a module missing from the cache is converted from the
   * SPIR-V: on a background thread when pending is given (the call returns null and sets
   * *pending until a later call finds the WGSL), otherwise at once.
   *
   * @return Null when the module cannot be made (a cache miss with wgsl_only, or still converting).
   */
  wgpu::ShaderModule CreateSPIRVModule(const char* label, const u32* code, size_t word_count,
                                       bool allow_non_uniform_derivatives, u64 cache_key = 0,
                                       bool* pending = nullptr) const;
  /**
   * The module for a WGSL cache key, made once and then shared (CreateSPIRVModule returns the same
   * object for that key), so a pipeline created ahead of time from a pipeline list matches.
   *
   * @return Null when the key is not in the WGSL cache.
   */
  wgpu::ShaderModule GetCachedModule(u64 key, const char* label = nullptr) const;
  /**
   * A compute pipeline's bind group layout, cached: GetBindGroupLayout makes a new object every
   * call (a JS object with emdawnwebgpu). The cache keeps the pipeline alive. Command processor
   * thread only.
   */
  const wgpu::BindGroupLayout& GetBindGroupLayout(const wgpu::ComputePipeline& pipeline,
                                                  u32 group) const;

  /**
   * Device::CreateBindGroup with a cache. Groups repeat every frame (the same textures reload
   * from the same addresses through the same scratch buffers, with constants from
   * WebGPUCommandProcessor::AllocateStableUniform), and each creation is several JS calls in
   * the browser. The cache keeps the layout and every resource alive, so their addresses stay
   * unique, and empties itself when it grows past a bound: use it for long-lived resources
   * (not texture cache views, which would outlive eviction). Command processor thread only.
   */
  wgpu::BindGroup CreateBindGroupCached(const wgpu::BindGroupDescriptor& descriptor) const;
  /** Cached bind group lookups and creations so far. */
  u64 GetBindGroupCacheHits() const { return bind_group_cache_hits_; }
  u64 GetBindGroupCacheMisses() const { return bind_group_cache_misses_; }

  /** Number of SPIR-V modules missing from the WGSL cache so far. */
  u64 GetWGSLCacheMissCount() const { return wgsl_cache_misses_.load(); }
  /** Modules converted from SPIR-V at run time (browser with Tint), and failures. */
  u64 GetWGSLConvertedCount() const { return wgsl_converted_.load(); }
  u64 GetWGSLConvertFailedCount() const { return wgsl_convert_failed_.load(); }

 private:
  const WebGPUSettings& settings_;
  wgpu::Instance instance_;
  wgpu::Adapter adapter_;
  wgpu::Device device_;
  wgpu::Queue queue_;
  wgpu::Limits limits_;
  LostState lost_state_;

  void LoadWGSLCache();
  // SPIR-V hash (XXH3 64) to WGSL source, loaded once.
  std::unordered_map<u64, std::string> wgsl_cache_;
  mutable std::mutex spirv_dump_mutex_;
  mutable std::unordered_map<u64, bool> spirv_dumped_;
  mutable std::atomic<u64> wgsl_cache_misses_{0};
  mutable std::atomic<u64> wgsl_converted_{0};
  mutable std::atomic<u64> wgsl_convert_failed_{0};
  /** WGSL for a cache key: the shipped cache, then run-time conversions (under convert_mutex_). */
  const std::string* FindWGSL(u64 key) const;
#if REX_TINT_WEB
  bool ConvertSPIRV(u64 key, const u32* code, size_t word_count) const;
  void ConvertThread() const;
  struct PendingConversion {
    u64 key;
    std::vector<u32> spirv;
  };
  mutable std::mutex convert_mutex_;
  mutable std::condition_variable convert_cv_;
  mutable std::deque<PendingConversion> convert_queue_;
  // 1: queued or converting, 2: failed. Converted modules move to converted_.
  mutable std::unordered_map<u64, u8> convert_state_;
  mutable std::unordered_map<u64, std::string> converted_;
  mutable std::thread convert_thread_;
  mutable bool convert_stop_ = false;
#endif
  mutable std::mutex wgsl_modules_mutex_;
  mutable std::unordered_map<u64, wgpu::ShaderModule> wgsl_modules_;
  struct CachedBindGroupLayout {
    wgpu::ComputePipeline pipeline;
    wgpu::BindGroupLayout layout;
  };
  mutable std::unordered_map<u64, CachedBindGroupLayout> bind_group_layouts_;
  struct CachedBindGroup {
    // Layout, then (binding, buffer, offset, size, texture view, sampler) per entry.
    std::vector<u64> key;
    wgpu::BindGroupLayout layout;
    std::vector<wgpu::Buffer> buffers;
    std::vector<wgpu::TextureView> texture_views;
    std::vector<wgpu::Sampler> samplers;
    wgpu::BindGroup group;
  };
  mutable std::unordered_multimap<u64, CachedBindGroup> bind_groups_;
  mutable u64 bind_group_cache_hits_ = 0;
  mutable u64 bind_group_cache_misses_ = 0;
};

}  // namespace rex::gpu::webgpu
