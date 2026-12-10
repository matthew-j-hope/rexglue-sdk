/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <cstdint>

#include <rex/assert.h>
#include "gpu/xenos/vulkan/shader.h"
#include <rex/logging/log_category.h>
#include "gpu/xenos/host/vulkan/vulkan_provider.h"
#include "gpu/xenos/pipeline/shader/spirv_translator.h"

namespace rex::gpu::vulkan {

VulkanShader::VulkanTranslation::~VulkanTranslation() {
  if (shader_module_) {
    const gpu::vulkan::VulkanDevice* const vulkan_device =
        static_cast<const VulkanShader&>(GetShader()).vulkan_device_;
    vulkan_device->GetFunctions().vkDestroyShaderModule(vulkan_device->GetDevice(), shader_module_,
                                                        nullptr);
  }
}

VkShaderModule VulkanShader::VulkanTranslation::GetOrCreateShaderModule() {
  if (!IsValid()) {
    return VK_NULL_HANDLE;
  }
  if (shader_module_ != VK_NULL_HANDLE) {
    return shader_module_;
  }
  const gpu::vulkan::VulkanDevice* const vulkan_device =
      static_cast<const VulkanShader&>(GetShader()).vulkan_device_;
  VkShaderModuleCreateInfo shader_module_create_info;
  shader_module_create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  shader_module_create_info.pNext = nullptr;
  shader_module_create_info.flags = 0;
  shader_module_create_info.codeSize = GetTranslatedBinary().size();
  shader_module_create_info.pCode = reinterpret_cast<const u32*>(GetTranslatedBinary().data());
  if (vulkan_device->GetFunctions().vkCreateShaderModule(vulkan_device->GetDevice(),
                                                         &shader_module_create_info, nullptr,
                                                         &shader_module_) != VK_SUCCESS) {
    REXGPU_ERROR(
        "VulkanShader::VulkanTranslation failed to create a Vulkan shader "
        "module for shader {:016X} modification {:016X}",
        GetShader().GetUcodeDataHash(), GetModification());
    Invalidate();
    return VK_NULL_HANDLE;
  }
  return shader_module_;
}

VulkanShader::VulkanShader(const gpu::vulkan::VulkanDevice* const vulkan_device,
                           const xenos::ShaderType shader_type, const u64 ucode_data_hash,
                           const u32* const ucode_dwords, const size_t ucode_dword_count,
                           const std::endian ucode_source_endian)
    : SPIRVShader(shader_type, ucode_data_hash, ucode_dwords, ucode_dword_count,
                  ucode_source_endian),
      vulkan_device_(vulkan_device) {
  REX_ASSERT(vulkan_device != nullptr);
}

std::unique_ptr<Shader::Translation> VulkanShader::CreateTranslationInstance(u64 modification) {
  return std::make_unique<VulkanTranslation>(*this, modification);
}

}  // namespace rex::gpu::vulkan

namespace rex::gpu {

SPIRVShaderTranslator::Features::Features(const gpu::vulkan::VulkanDevice* const vulkan_device)
    : max_storage_buffer_range(vulkan_device->GetProperties().maxStorageBufferRange),
      full_draw_index_uint32(vulkan_device->GetProperties().fullDrawIndexUint32),
      vertex_pipeline_stores_and_atomics(
          vulkan_device->GetProperties().vertexPipelineStoresAndAtomics),
      fragment_stores_and_atomics(vulkan_device->GetProperties().fragmentStoresAndAtomics),
      clip_distance(vulkan_device->GetProperties().shaderClipDistance),
      cull_distance(vulkan_device->GetProperties().shaderCullDistance),
      image_view_format_swizzle(vulkan_device->GetProperties().imageViewFormatSwizzle),
      signed_zero_inf_nan_preserve_float32(
          vulkan_device->GetProperties().shaderSignedZeroInfNanPreserveFloat32),
      denorm_flush_to_zero_float32(vulkan_device->GetProperties().shaderDenormFlushToZeroFloat32),
      rounding_mode_rte_float32(vulkan_device->GetProperties().shaderRoundingModeRTEFloat32),
      fragment_shader_sample_interlock(
          vulkan_device->GetProperties().fragmentShaderSampleInterlock),
      demote_to_helper_invocation(vulkan_device->GetProperties().shaderDemoteToHelperInvocation),
      sample_rate_shading(vulkan_device->GetProperties().sampleRateShading) {
  const u32 vulkan_api_version = vulkan_device->GetProperties().apiVersion;
  if (vulkan_api_version >= VK_MAKE_API_VERSION(0, 1, 2, 0)) {
    spirv_version = spv::Spv_1_5;
  } else if (vulkan_device->GetExtensions().ext_1_2_KHR_spirv_1_4) {
    spirv_version = spv::Spv_1_4;
  } else if (vulkan_api_version >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
    spirv_version = spv::Spv_1_3;
  } else {
    spirv_version = spv::Spv_1_0;
  }
}

}  // namespace rex::gpu
