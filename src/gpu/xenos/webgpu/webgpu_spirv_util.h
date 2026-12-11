/**
 * @file        gpu/xenos/webgpu/webgpu_spirv_util.h
 * @brief       Changes to prebuilt SPIR-V so WebGPU accepts it
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include <rex/types.h>

namespace rex::gpu::webgpu {

/**
 * Turns the push constant block of a SPIR-V module into a uniform buffer at the given descriptor
 * set (bind group) and binding. WebGPU has no push constants; the block keeps its Block
 * decoration and member offsets, which std140 accepts for scalar members.
 *
 * @return False when the module is malformed. A module without push constants is unchanged.
 */
bool SPIRVPushConstantsToUniformBuffer(std::vector<u32>& spirv, u32 set, u32 binding);

class WebGPUProvider;

/**
 * Creates a compute pipeline (entry point "main", automatic layout) from a prebuilt SPIR-V
 * shader, with its push constants moved to a uniform buffer at binding 0 of constants_group.
 *
 * @param error_out Receives the reason when the shader is rejected.
 * @return Null on failure.
 */
wgpu::ComputePipeline CreatePrebuiltComputePipeline(const WebGPUProvider& provider,
                                                    const u32* code, size_t size_bytes,
                                                    u32 constants_group, const char* label,
                                                    std::string& error_out);

}  // namespace rex::gpu::webgpu
