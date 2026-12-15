/**
 * @file        gpu/xenos/xenos_provider_module.h
 * @brief       The module that provides one Xenos graphics driver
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
#include <string_view>

#include <rex/driver.h>
#include <rex/driver_module.h>
#include <rex/driver_registration.h>
#include <rex/gpu/graphics_driver.h>
#include <rex/gpu/graphics_system.h>

#include "gpu/xenos/xenos_counters.h"
#include "gpu/xenos/xenos_graphics_driver_base.h"

namespace rex::gpu {

template <typename Driver>
std::unique_ptr<IDriver> CreateXenosDriver() {
  return std::make_unique<Driver>();
}

/**
 * The module providing one Xenos graphics driver. Traits gives `Driver` (the driver class),
 * `kDriverName` (the name players select it by), `kModuleName`, and optionally a static
 * `Result<void> CheckAvailable()` that Init returns.
 */
template <typename Traits>
class XenosProviderModule final : public IModule, public IDriverModule {
 public:
  REX_MODULE_SERVES(::rex::IDriverModule)

  std::string_view GetName() const override { return Traits::kModuleName; }
  std::span<const InterfaceType> GetRequiredInterfaces() const override { return kRequired; }
  [[nodiscard]] Result<void> Connect(IInterfaceFactory& factory) override {
    rex::memory::SetTagName(rex::gpu::kGPU, "GPU");
    rex::gpu::RegisterXenosCounters();
    if (auto* graphics = factory.Get<IGraphicsSystem>()) {
      XenosGraphicsDriverBase::SetGraphicsSettings(&graphics->GetSettings());
    }
    return {};
  }
  void Disconnect() override { XenosGraphicsDriverBase::SetGraphicsSettings(nullptr); }
  [[nodiscard]] Result<void> Init() override {
    if constexpr (requires { Traits::CheckAvailable(); }) {
      return Traits::CheckAvailable();
    } else {
      return {};
    }
  }
  void Shutdown() override {}
  IInterface* QueryInterface(std::string_view name, u32 version) override {
    return FindModuleInterface<IDriverModule>(*this, name, version);
  }
  std::span<const DriverRegistration> GetDrivers() const override { return kDrivers; }

 private:
  static constexpr std::array<InterfaceType, 1> kRequired = {IGraphicsSystem::kInterface};
  static constexpr std::array<DriverRegistration, 1> kDrivers = {
      DriverRegistration{DriverType::kGraphics, Traits::kDriverName, GraphicsFamily::kXenos,
                         &CreateXenosDriver<typename Traits::Driver>}};
};

}  // namespace rex::gpu
