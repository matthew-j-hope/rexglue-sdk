/**
 * @file        gpu/xenos/pipeline/shader/spirv_system_constants.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include "gpu/xenos/draw_state.h"
#include "gpu/xenos/pipeline/shader/spirv_translator.h"
#include "gpu/xenos/primitive_processor.h"

namespace rex::gpu {

class TextureCache;

/** What the system constants of a draw depend on besides the registers. */
struct SPIRVSystemConstantsInputs {
  bool primitive_polygonal;
  const PrimitiveProcessor::ProcessingResult& primitive_processing_result;
  bool shader_32bit_index_dma;
  u32 compute_memexport_vertex_count;
  const draw_state::HostViewport& viewport_info;
  u32 used_texture_mask;
  xenos::reg::RB_DEPTHCONTROL normalized_depth_control;
  u32 normalized_color_mask;

  bool edram_fragment_shader_interlock;
  bool host_render_targets;
  u32 draw_resolution_scale_x;
  u32 draw_resolution_scale_y;
  bool gamma_render_target_as_unorm16;
  bool fixed_rg16_truncated_to_minus_1_to_1;
  bool fixed_rgba16_truncated_to_minus_1_to_1;

  /** Null when the backend has no texture cache yet: unsigned, unscaled textures. */
  const TextureCache* texture_cache;
  /** Whether the shader swizzles textures, for hosts without view component swizzles. */
  bool write_texture_swizzles;
  /** Host swizzle of the textures without a texture cache. */
  u32 default_texture_host_swizzle;
};

/**
 * Updates the system constants of the SPIR-V translator for a draw.
 *
 * @return Whether any constant changed.
 */
bool UpdateSPIRVSystemConstants(const xenos::RegisterFile& regs,
                                const SPIRVSystemConstantsInputs& inputs,
                                SPIRVShaderTranslator::SystemConstants& constants);

}  // namespace rex::gpu
