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
#include <memory>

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

  const wgpu::Instance& GetInstance() const { return instance_; }
  const wgpu::Adapter& GetAdapter() const { return adapter_; }
  const wgpu::Device& GetDevice() const { return device_; }
  const wgpu::Queue& GetQueue() const { return queue_; }
  const wgpu::Limits& GetLimits() const { return limits_; }
  const WebGPUSettings& GetSettings() const { return settings_; }
  bool IsDeviceLost() const { return device_lost_.load(std::memory_order_acquire); }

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

 private:
  const WebGPUSettings& settings_;
  wgpu::Instance instance_;
  wgpu::Adapter adapter_;
  wgpu::Device device_;
  wgpu::Queue queue_;
  wgpu::Limits limits_;
  std::atomic<bool> device_lost_{false};
};

}  // namespace rex::gpu::webgpu
