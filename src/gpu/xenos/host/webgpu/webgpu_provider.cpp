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
#include <chrono>
#include <atomic>
#include <span>
#include <string>
#include <string_view>
#include <algorithm>
#include <vector>

#include <fstream>
#include <iterator>
#include <cstring>
#include <format>
#include <mutex>

#include <xxhash.h>

#include <rex/logging/log_category.h>
#include <rex/platform.h>

#if REX_PLATFORM_EMSCRIPTEN
#include <emscripten/em_asm.h>
#endif
#if REX_TINT_WEB
#include <rex_tint_web.h>
#endif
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
                  WebGPUProvider::LostState* state) {
  state->lost.store(true, std::memory_order_release);
  // Destroyed is reported too unless the provider destroyed the device on shutdown: the
  // test_device_lost_at setting destroys it to stand in for a real loss.
  if (reason == wgpu::DeviceLostReason::CallbackCancelled ||
      (reason == wgpu::DeviceLostReason::Destroyed &&
       state->shutting_down.load(std::memory_order_acquire))) {
    return;
  }
  REXGPU_ERROR("WebGPU: device lost ({}): {}", static_cast<u32>(reason), ToStringView(message));
#if REX_PLATFORM_EMSCRIPTEN
  // Nothing rebuilds the GPU state: tell the page ({rexDeviceLost: message}), which reloads.
  const std::string text(ToStringView(message));
  EM_ASM(
      {
        const message = UTF8ToString($0);
        if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
          postMessage({rexDeviceLost : message});
        } else {
          dispatchEvent(new CustomEvent("rexdevicelost", {detail : message}));
        }
      },
      text.c_str());
#endif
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
#if REX_TINT_WEB
  {
    std::lock_guard<std::mutex> lock(convert_mutex_);
    convert_stop_ = true;
  }
  convert_cv_.notify_all();
  if (convert_thread_.joinable()) {
    convert_thread_.join();
  }
#endif
  if (device_) {
    lost_state_.shutting_down.store(true, std::memory_order_release);
    WaitForIdle();
    device_.Destroy();
  }
}

std::unique_ptr<WebGPUProvider> WebGPUProvider::Create(bool, const WebGPUSettings& settings) {
  auto provider = std::make_unique<WebGPUProvider>(Key{}, settings);
#if REX_PLATFORM_EMSCRIPTEN
  // Browser WebGPU objects belong to the worker that made them: the command processor creates the
  // device on its own thread (InitializeDevice from SetupContext).
  return provider;
#else
  if (!provider->InitializeDevice()) {
    return nullptr;
  }
  return provider;
#endif
}

bool WebGPUProvider::InitializeDevice() {
  if (device_) {
    return true;
  }
  const WebGPUSettings& settings = settings_;
  WebGPUProvider* provider = this;
#if REX_PLATFORM_EMSCRIPTEN
  // Waits need JSPI (or Asyncify) in the browser.
  static const std::array<wgpu::InstanceFeatureName, 1> kInstanceFeatures = {
      wgpu::InstanceFeatureName::TimedWaitAny,
  };
#else
  static const std::array<wgpu::InstanceFeatureName, 2> kInstanceFeatures = {
      wgpu::InstanceFeatureName::TimedWaitAny,
      wgpu::InstanceFeatureName::ShaderSourceSPIRV,
  };
#endif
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
    return false;
  }

  wgpu::RequestAdapterOptions adapter_options{};
  adapter_options.powerPreference = wgpu::PowerPreference::HighPerformance;
  const std::string backend = settings.backend.Get();
#if !REX_PLATFORM_EMSCRIPTEN
  if (backend == "vulkan") {
    adapter_options.backendType = wgpu::BackendType::Vulkan;
  } else if (backend == "d3d12") {
    adapter_options.backendType = wgpu::BackendType::D3D12;
  }
#endif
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
    return false;
  }
  provider->adapter_ = adapter;

  wgpu::AdapterInfo adapter_info;
  adapter.GetInfo(&adapter_info);
  REXGPU_INFO("WebGPU: adapter {} ({}), backend {}", ToStringView(adapter_info.device),
              ToStringView(adapter_info.description), BackendName(adapter_info.backendType));

  std::vector<wgpu::FeatureName> features;
  for (wgpu::FeatureName feature : {
#if !REX_PLATFORM_EMSCRIPTEN
           wgpu::FeatureName::ImplicitDeviceSynchronization,
#endif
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
    if (feature == wgpu::FeatureName::TextureCompressionBC &&
        !settings.texture_compression_bc.Get()) {
      continue;
    }
    if (adapter.HasFeature(feature)) {
      features.push_back(feature);
    }
  }
#if !REX_PLATFORM_EMSCRIPTEN
  if (!adapter.HasFeature(wgpu::FeatureName::ImplicitDeviceSynchronization)) {
    // The GPU thread and the present thread share the device.
    REXGPU_ERROR("WebGPU: the adapter has no implicit device synchronization");
    return false;
  }
#endif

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
                                          &provider->lost_state_);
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
    return false;
  }
  provider->device_ = device;
#if !REX_PLATFORM_EMSCRIPTEN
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
#endif
  provider->queue_ = device.GetQueue();
  device.GetLimits(&provider->limits_);
  REXGPU_INFO("WebGPU: device created, max buffer {} MB, max storage binding {} MB",
              provider->limits_.maxBufferSize >> 20,
              provider->limits_.maxStorageBufferBindingSize >> 20);
  provider->LoadWGSLCache();
  return true;
}

std::unique_ptr<Presenter> WebGPUProvider::CreatePresenter(
    const XenosGraphicsDriverBase& driver, Presenter::HostGPULossCallback host_gpu_loss_callback) {
  return WebGPUPresenter::Create(std::move(host_gpu_loss_callback), driver, *this);
}

std::unique_ptr<OverlayDrawer> WebGPUProvider::CreateImmediateDrawer() {
  return WebGPUImmediateDrawer::Create(*this);
}

const wgpu::BindGroupLayout& WebGPUProvider::GetBindGroupLayout(
    const wgpu::ComputePipeline& pipeline, u32 group) const {
  const u64 key = (u64(reinterpret_cast<uintptr_t>(pipeline.Get())) << 4) | group;
  auto it = bind_group_layouts_.find(key);
  if (it == bind_group_layouts_.end()) {
    it = bind_group_layouts_.emplace(key, CachedBindGroupLayout{pipeline,
                                                                pipeline.GetBindGroupLayout(group)})
             .first;
  }
  return it->second.layout;
}

wgpu::BindGroup WebGPUProvider::CreateBindGroupCached(
    const wgpu::BindGroupDescriptor& descriptor) const {
  constexpr size_t kEntryKeySize = 6;
  std::array<u64, 1 + kEntryKeySize * 8> key_storage;
  const size_t key_size = 1 + kEntryKeySize * descriptor.entryCount;
  bool cacheable = descriptor.entryCount <= 8 && !descriptor.nextInChain;
  for (size_t i = 0; cacheable && i < descriptor.entryCount; ++i) {
    cacheable = !descriptor.entries[i].nextInChain;
  }
  if (!cacheable) {
    return device_.CreateBindGroup(&descriptor);
  }
  key_storage[0] = u64(reinterpret_cast<uintptr_t>(descriptor.layout.Get()));
  for (size_t i = 0; i < descriptor.entryCount; ++i) {
    const wgpu::BindGroupEntry& entry = descriptor.entries[i];
    u64* entry_key = &key_storage[1 + kEntryKeySize * i];
    entry_key[0] = entry.binding;
    entry_key[1] = u64(reinterpret_cast<uintptr_t>(entry.buffer.Get()));
    entry_key[2] = entry.offset;
    entry_key[3] = entry.size;
    entry_key[4] = u64(reinterpret_cast<uintptr_t>(entry.textureView.Get()));
    entry_key[5] = u64(reinterpret_cast<uintptr_t>(entry.sampler.Get()));
  }
  const std::span<const u64> key(key_storage.data(), key_size);
  const u64 hash = XXH3_64bits(key.data(), key.size_bytes());
  auto [first, last] = bind_groups_.equal_range(hash);
  for (auto it = first; it != last; ++it) {
    if (std::equal(key.begin(), key.end(), it->second.key.begin(), it->second.key.end())) {
      ++bind_group_cache_hits_;
      return it->second.group;
    }
  }
  ++bind_group_cache_misses_;
  wgpu::BindGroup group = device_.CreateBindGroup(&descriptor);
  if (!group) {
    return group;
  }
  // A bound, not an LRU: emptying now and then keeps dead scratch buffers from piling up.
  if (bind_groups_.size() >= 16384) {
    bind_groups_.clear();
  }
  CachedBindGroup cached;
  cached.key.assign(key.begin(), key.end());
  cached.layout = descriptor.layout;
  for (size_t i = 0; i < descriptor.entryCount; ++i) {
    const wgpu::BindGroupEntry& entry = descriptor.entries[i];
    if (entry.buffer) {
      cached.buffers.push_back(entry.buffer);
    }
    if (entry.textureView) {
      cached.texture_views.push_back(entry.textureView);
    }
    if (entry.sampler) {
      cached.samplers.push_back(entry.sampler);
    }
  }
  cached.group = group;
  bind_groups_.emplace(hash, std::move(cached));
  return group;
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

void WebGPUProvider::LoadWGSLCache() {
  const std::string& path = settings_.wgsl_cache.Get();
  if (path.empty()) {
    return;
  }
  // "KPWGSL1\n", then per module: hash (u64 little-endian), size (u32), WGSL text.
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    REXGPU_ERROR("WebGPU: cannot open the WGSL cache {}", path);
    return;
  }
  std::vector<u8> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  static constexpr char kMagic[] = "KPWGSL1\n";
  if (data.size() < 8 || std::memcmp(data.data(), kMagic, 8) != 0) {
    REXGPU_ERROR("WebGPU: {} is not a WGSL cache", path);
    return;
  }
  size_t offset = 8;
  while (offset + 12 <= data.size()) {
    u64 hash;
    u32 size;
    std::memcpy(&hash, data.data() + offset, sizeof(hash));
    std::memcpy(&size, data.data() + offset + 8, sizeof(size));
    offset += 12;
    if (offset + size > data.size()) {
      REXGPU_ERROR("WebGPU: the WGSL cache {} is truncated", path);
      break;
    }
    wgsl_cache_.emplace(hash, std::string(reinterpret_cast<const char*>(data.data() + offset), size));
    offset += size;
  }
  REXGPU_INFO("WebGPU: {} shader modules in the WGSL cache {}", wgsl_cache_.size(), path);
}

wgpu::ShaderModule WebGPUProvider::CreateSPIRVModule(const char* label, const u32* code,
                                                     size_t word_count,
                                                     bool allow_non_uniform_derivatives,
                                                     u64 cache_key, bool* pending) const {
  const u64 hash = cache_key ? cache_key : XXH3_64bits(code, word_count * sizeof(u32));
  const std::string& dump = settings_.spirv_dump.Get();
  if (!dump.empty()) {
    std::lock_guard<std::mutex> lock(spirv_dump_mutex_);
    if (spirv_dumped_.emplace(hash, true).second) {
      const std::string path = std::format("{}/{:016X}.spv", dump, hash);
      std::ofstream file(path, std::ios::binary);
      file.write(reinterpret_cast<const char*>(code),
                 static_cast<std::streamsize>(word_count * sizeof(u32)));
      if (!file) {
        REXGPU_ERROR("WebGPU: cannot write {}", path);
      }
    }
  }
  if (FindWGSL(hash)) {
    return GetCachedModule(hash, label);
  }
#if REX_TINT_WEB
  // Convert with Tint: in the background for guest shaders (their draws are skipped meanwhile,
  // never stalled), at once for the backend's own shaders.
  if (pending) {
    std::lock_guard<std::mutex> lock(convert_mutex_);
    auto [state, inserted] = convert_state_.emplace(hash, u8(1));
    if (inserted) {
      ++wgsl_cache_misses_;
      REXGPU_WARN("WebGPU: shader module {:016X} is not in the WGSL cache, converting it", hash);
      convert_queue_.push_back({hash, std::vector<u32>(code, code + word_count)});
      if (!convert_thread_.joinable()) {
        convert_thread_ = std::thread([this] { ConvertThread(); });
      }
      convert_cv_.notify_one();
    }
    *pending = state->second == 1;
    return nullptr;
  }
  ++wgsl_cache_misses_;
  REXGPU_WARN("WebGPU: shader module {} ({:016X}) is not in the WGSL cache, converting it",
              label ? label : "", hash);
  if (ConvertSPIRV(hash, code, word_count)) {
    return GetCachedModule(hash, label);
  }
  return nullptr;
#else
  (void)pending;  // Without Tint here, a miss is either SPIR-V for Dawn or no module at all.
  if (!wgsl_cache_.empty() || settings_.wgsl_only.Get()) {
    ++wgsl_cache_misses_;
    REXGPU_WARN("WebGPU: shader module {} ({:016X}) is not in the WGSL cache", label ? label : "",
                hash);
  }
#endif
#if REX_PLATFORM_EMSCRIPTEN
  return nullptr;
#else
  if (settings_.wgsl_only.Get()) {
    return nullptr;
  }
  wgpu::ShaderSourceSPIRV source{};
  source.codeSize = static_cast<u32>(word_count);
  source.code = code;
  wgpu::DawnShaderModuleSPIRVOptionsDescriptor spirv_options{};
  if (allow_non_uniform_derivatives) {
    spirv_options.allowNonUniformDerivatives = true;
    source.nextInChain = &spirv_options;
  }
  wgpu::ShaderModuleDescriptor descriptor{};
  descriptor.nextInChain = &source;
  descriptor.label = label;
  return device_.CreateShaderModule(&descriptor);
#endif
}

const std::string* WebGPUProvider::FindWGSL(u64 key) const {
  auto source = wgsl_cache_.find(key);
  if (source != wgsl_cache_.end()) {
    return &source->second;
  }
#if REX_TINT_WEB
  // Entries are never removed, so the string stays where it is.
  std::lock_guard<std::mutex> lock(convert_mutex_);
  auto converted = converted_.find(key);
  if (converted != converted_.end()) {
    return &converted->second;
  }
#endif
  return nullptr;
}

#if REX_TINT_WEB
bool WebGPUProvider::ConvertSPIRV(u64 key, const u32* code, size_t word_count) const {
  std::string wgsl, error;
  const auto started = std::chrono::steady_clock::now();
  const bool converted = tint_web::SpirvToWgsl(code, word_count, wgsl, error);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - started)
                      .count();
  std::lock_guard<std::mutex> lock(convert_mutex_);
  if (!converted) {
    ++wgsl_convert_failed_;
    convert_state_[key] = 2;
    REXGPU_ERROR("WebGPU: converting shader module {:016X} failed: {}", key, error);
    return false;
  }
  ++wgsl_converted_;
  converted_.emplace(key, std::move(wgsl));
  convert_state_.erase(key);
  REXGPU_INFO("WebGPU: converted shader module {:016X} in {} ms", key, ms);
  return true;
}

void WebGPUProvider::ConvertThread() const {
  for (;;) {
    PendingConversion conversion;
    {
      std::unique_lock<std::mutex> lock(convert_mutex_);
      convert_cv_.wait(lock, [this] { return convert_stop_ || !convert_queue_.empty(); });
      if (convert_stop_) {
        return;
      }
      conversion = std::move(convert_queue_.front());
      convert_queue_.pop_front();
    }
    ConvertSPIRV(conversion.key, conversion.spirv.data(), conversion.spirv.size());
  }
}
#endif

wgpu::ShaderModule WebGPUProvider::GetCachedModule(u64 key, const char* label) const {
  const std::string* source = FindWGSL(key);
  if (!source) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(wgsl_modules_mutex_);
  wgpu::ShaderModule& module = wgsl_modules_[key];
  if (!module) {
    module = CreateWGSLModule(label, source->c_str());
  }
  return module;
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
