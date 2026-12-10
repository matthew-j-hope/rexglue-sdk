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

#include <vector>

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

}  // namespace rex::gpu::webgpu
