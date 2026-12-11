/**
 * @file        gpu/xenos/host/webgpu/webgpu_provider.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/host/webgpu/webgpu_provider.h"

#include <array>
#include <atomic>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <rex/logging/log_category.h>
#include <rex/platform.h>

#if !REX_PLATFORM_EMSCRIPTEN
#include <dawn/native/DawnNative.h>
#endif
#if REX_PLATFORM_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "gpu/xenos/host/webgpu/webgpu_immediate_drawer.h"
#include "gpu/xenos/host/webgpu/webgpu_presenter.h"

namespace rex::gpu::webgpu {

namespace {

std::string_view ToStringView(wgpu::StringView view) {
  if (view.data == nullptr) {
    return {};
  }
  if (view.length == wgpu::kStrlen) {
    return std::string_view(view.data);
  }
  return std::string_view(view.data, view.length);
}

const char* BackendName(wgpu::BackendType type) {
  switch (type) {
    case wgpu::BackendType::D3D11:
      return "D3D11";
    case wgpu::BackendType::D3D12:
      return "D3D12";
    case wgpu::BackendType::Metal:
      return "Metal";
    case wgpu::BackendType::Vulkan:
      return "Vulkan";
    case wgpu::BackendType::OpenGL:
      return "OpenGL";
    case wgpu::BackendType::OpenGLES:
      return "OpenGLES";
    case wgpu::BackendType::WebGPU:
      return "WebGPU";
    case wgpu::BackendType::Null:
      return "Null";
    default:
      return "unknown";
  }
}

void OnDeviceLost(const wgpu::Device&, wgpu::DeviceLostReason reason, wgpu::StringView message,
                  std::atomic<bool>* lost) {
  lost->store(true, std::memory_order_release);
  if (reason == wgpu::DeviceLostReason::Destroyed ||
      reason == wgpu::DeviceLostReason::CallbackCancelled) {
    return;
  }
  REXGPU_ERROR("WebGPU: device lost ({}): {}", static_cast<u32>(reason), ToStringView(message));
}

void OnUncapturedError(const wgpu::Device&, wgpu::ErrorType type, wgpu::StringView message,
                       std::atomic<u32>* count) {
  // A broken pipeline repeats its error every draw; the first ones are enough.
  const u32 index = count->fetch_add(1, std::memory_order_relaxed);
  if (index < 64) {
    REXGPU_ERROR("WebGPU: error {}: {}", static_cast<u32>(type), ToStringView(message));
  } else if (index == 64) {
    REXGPU_ERROR("WebGPU: further errors are not logged");
  }
}

std::atomic<u32> uncaptured_error_count{0};

}  // namespace

WebGPUProvider::~WebGPUProvider() {
  if (device_) {
    WaitForIdle();
    device_.Destroy();
  }
}

std::unique_ptr<WebGPUProvider> WebGPUProvider::Create(bool, const WebGPUSettings& settings) {
  auto provider = std::make_unique<WebGPUProvider>(Key{}, settings);

  static const std::array<wgpu::InstanceFeatureName, 2> kInstanceFeatures = {
      wgpu::InstanceFeatureName::TimedWaitAny,
      wgpu::InstanceFeatureName::ShaderSourceSPIRV,
  };
  wgpu::InstanceDescriptor instance_descriptor{};
  instance_descriptor.requiredFeatureCount = kInstanceFeatures.size();
  instance_descriptor.requiredFeatures = kInstanceFeatures.data();
#if !REX_PLATFORM_EMSCRIPTEN
  // Dawn opens vulkan-1.dll, d3dcompiler_47.dll and dxcompiler.dll by full path only.
  static std::string system_directory;
  static std::string executable_directory;
  static std::array<std::string_view, 2> search_paths;
  size_t search_path_count = 0;
#if REX_PLATFORM_WIN32
  {
    char buffer[MAX_PATH];
    UINT length = GetSystemDirectoryA(buffer, MAX_PATH);
    if (length > 0 && length < MAX_PATH) {
      system_directory.assign(buffer, length);
      system_directory += '\\';
    }
    DWORD module_length = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
    if (module_length > 0 && module_length < MAX_PATH) {
      executable_directory.assign(buffer, module_length);
      executable_directory.resize(executable_directory.find_last_of("\\/") + 1);
    }
  }
#endif
  if (!executable_directory.empty()) {
    search_paths[search_path_count++] = executable_directory;
  }
  if (!system_directory.empty()) {
    search_paths[search_path_count++] = system_directory;
  }
  dawn::native::DawnInstanceDescriptor dawn_instance_descriptor;
  dawn_instance_descriptor.additionalRuntimeSearchPaths =
      std::span<std::string_view>(search_paths.data(), search_path_count);
  if (settings.validation.Get()) {
    dawn_instance_descriptor.backendValidationLevel = dawn::native::BackendValidationLevel::Full;
  }
  instance_descriptor.nextInChain = &dawn_instance_descriptor;
#endif
  provider->instance_ = wgpu::CreateInstance(&instance_descriptor);
  if (!provider->instance_) {
    REXGPU_ERROR("WebGPU: failed to create the instance");
    return nullptr;
  }

  wgpu::RequestAdapterOptions adapter_options{};
  adapter_options.powerPreference = wgpu::PowerPreference::HighPerformance;
  const std::string backend = settings.backend.Get();
  if (backend == "vulkan") {
    adapter_options.backendType = wgpu::BackendType::Vulkan;
  } else if (backend == "d3d12") {
    adapter_options.backendType = wgpu::BackendType::D3D12;
  }
  wgpu::Adapter adapter;
  std::string adapter_error;
  provider->Wait(provider->instance_.RequestAdapter(
      &adapter_options, wgpu::CallbackMode::WaitAnyOnly,
      [&adapter, &adapter_error](wgpu::RequestAdapterStatus status, wgpu::Adapter result,
                                 wgpu::StringView message) {
        if (status == wgpu::RequestAdapterStatus::Success) {
          adapter = std::move(result);
        } else {
          adapter_error = ToStringView(message);
        }
      }));
  if (!adapter) {
    REXGPU_ERROR("WebGPU: no adapter for backend '{}': {}", backend, adapter_error);
    return nullptr;
  }
  provider->adapter_ = adapter;

  wgpu::AdapterInfo adapter_info;
  adapter.GetInfo(&adapter_info);
  REXGPU_INFO("WebGPU: adapter {} ({}), backend {}", ToStringView(adapter_info.device),
              ToStringView(adapter_info.description), BackendName(adapter_info.backendType));

  std::vector<wgpu::FeatureName> features;
  for (wgpu::FeatureName feature : {
           wgpu::FeatureName::ImplicitDeviceSynchronization,
           wgpu::FeatureName::TextureCompressionBC,
           wgpu::FeatureName::Float32Filterable,
           wgpu::FeatureName::DepthClipControl,
           wgpu::FeatureName::ClipDistances,
           wgpu::FeatureName::DualSourceBlending,
           wgpu::FeatureName::IndirectFirstInstance,
           wgpu::FeatureName::Depth32FloatStencil8,
           // Renderable 16-bit snorm, for the clamping of Xenos 16-bit fixed-point targets.
           wgpu::FeatureName::TextureFormatsTier1,
       }) {
    if (adapter.HasFeature(feature)) {
      features.push_back(feature);
    }
  }
  if (!adapter.HasFeature(wgpu::FeatureName::ImplicitDeviceSynchronization)) {
    // The GPU thread and the present thread share the device.
    REXGPU_ERROR("WebGPU: the adapter has no implicit device synchronization");
    return nullptr;
  }

  wgpu::Limits adapter_limits;
  adapter.GetLimits(&adapter_limits);

  // Ask for the adapter's limits rather than the defaults: shared memory is a 512 MB buffer.
  wgpu::Limits required_limits = adapter_limits;

  wgpu::DeviceDescriptor device_descriptor{};
  device_descriptor.label = "rexglue";
  device_descriptor.requiredFeatureCount = features.size();
  device_descriptor.requiredFeatures = features.data();
  device_descriptor.requiredLimits = &required_limits;
  device_descriptor.SetDeviceLostCallback(wgpu::CallbackMode::AllowSpontaneous, OnDeviceLost,
                                          &provider->device_lost_);
  device_descriptor.SetUncapturedErrorCallback(OnUncapturedError, &uncaptured_error_count);
#if !REX_PLATFORM_EMSCRIPTEN
  std::vector<const char*> enabled_toggles = {"allow_unsafe_apis"};
  std::vector<const char*> disabled_toggles;
  if (!settings.use_dxc.Get()) {
    disabled_toggles.push_back("use_dxc");
  }
  wgpu::DawnTogglesDescriptor toggles;
  toggles.enabledToggleCount = enabled_toggles.size();
  toggles.enabledToggles = enabled_toggles.data();
  toggles.disabledToggleCount = disabled_toggles.size();
  toggles.disabledToggles = disabled_toggles.data();
  device_descriptor.nextInChain = &toggles;
#endif

  wgpu::Device device;
  std::string device_error;
  provider->Wait(adapter.RequestDevice(
      &device_descriptor, wgpu::CallbackMode::WaitAnyOnly,
      [&device, &device_error](wgpu::RequestDeviceStatus status, wgpu::Device result,
                               wgpu::StringView message) {
        if (status == wgpu::RequestDeviceStatus::Success) {
          device = std::move(result);
        } else {
          device_error = ToStringView(message);
        }
      }));
  if (!device) {
    REXGPU_ERROR("WebGPU: failed to create the device: {}", device_error);
    return nullptr;
  }
  provider->device_ = device;
  // Dawn reports details here, such as the spirv-val message behind a rejected shader.
  device.SetLoggingCallback([](wgpu::LoggingType type, wgpu::StringView message) {
    static std::atomic<u32> logged{0};
    if (type == wgpu::LoggingType::Verbose || type == wgpu::LoggingType::Info ||
        logged.fetch_add(1) >= 64) {
      return;
    }
    REXGPU_WARN("WebGPU: Dawn {}: {}", type == wgpu::LoggingType::Error ? "error" : "warning",
                std::string_view(message.data, message.length));
  });
  provider->queue_ = device.GetQueue();
  device.GetLimits(&provider->limits_);
  REXGPU_INFO("WebGPU: device created, max buffer {} MB, max storage binding {} MB",
              provider->limits_.maxBufferSize >> 20,
              provider->limits_.maxStorageBufferBindingSize >> 20);
  return provider;
}

std::unique_ptr<Presenter> WebGPUProvider::CreatePresenter(
    const XenosGraphicsDriverBase& driver, Presenter::HostGPULossCallback host_gpu_loss_callback) {
  return WebGPUPresenter::Create(std::move(host_gpu_loss_callback), driver, *this);
}

std::unique_ptr<OverlayDrawer> WebGPUProvider::CreateImmediateDrawer() {
  return WebGPUImmediateDrawer::Create(*this);
}

bool WebGPUProvider::Wait(const wgpu::Future& future, u64 timeout_ns) const {
  return instance_.WaitAny(future, timeout_ns) == wgpu::WaitStatus::Success;
}

bool WebGPUProvider::WaitForIdle() const {
  if (!queue_ || IsDeviceLost()) {
    return false;
  }
  bool success = false;
  Wait(queue_.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                  [&success](wgpu::QueueWorkDoneStatus status, wgpu::StringView) {
                                    success = status == wgpu::QueueWorkDoneStatus::Success;
                                  }));
  return success;
}

wgpu::ShaderModule WebGPUProvider::CreateWGSLModule(const char* label, const char* source) const {
  wgpu::ShaderSourceWGSL wgsl{};
  wgsl.code = source;
  wgpu::ShaderModuleDescriptor descriptor{};
  descriptor.nextInChain = &wgsl;
  descriptor.label = label;
  return device_.CreateShaderModule(&descriptor);
}

}  // namespace rex::gpu::webgpu
