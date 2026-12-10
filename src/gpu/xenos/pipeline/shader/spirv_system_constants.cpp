/**
 * @file        gpu/xenos/pipeline/shader/spirv_system_constants.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/pipeline/shader/spirv_system_constants.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <span>
#include <utility>

#include <rex/bit.h>

#include "gpu/xenos/pipeline/render_target/cache.h"
#include "gpu/xenos/pipeline/texture/cache.h"

namespace rex::gpu {

bool UpdateSPIRVSystemConstants(const xenos::RegisterFile& regs,
                                const SPIRVSystemConstantsInputs& inputs,
                                SPIRVShaderTranslator::SystemConstants& constants) {
    auto pa_cl_clip_cntl = regs.Get<xenos::reg::PA_CL_CLIP_CNTL>();
  auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  auto pa_su_sc_mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
  auto rb_alpha_ref = regs.Get<f32>(xenos::Register::RB_ALPHA_REF);
  auto rb_colorcontrol = regs.Get<xenos::reg::RB_COLORCONTROL>();
  auto rb_depth_info = regs.Get<xenos::reg::RB_DEPTH_INFO>();
  auto rb_stencilrefmask = regs.Get<xenos::reg::RB_STENCILREFMASK>();
  auto rb_stencilrefmask_bf =
      regs.Get<xenos::reg::RB_STENCILREFMASK>(xenos::Register::RB_STENCILREFMASK_BF);
  auto rb_surface_info = regs.Get<xenos::reg::RB_SURFACE_INFO>();
  auto vgt_dma_size = regs.Get<xenos::reg::VGT_DMA_SIZE>();
  auto vgt_draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  auto vgt_indx_offset = regs.Get<i32>(xenos::Register::VGT_INDX_OFFSET);
  auto vgt_max_vtx_indx = regs.Get<u32>(xenos::Register::VGT_MAX_VTX_INDX);
  auto vgt_min_vtx_indx = regs.Get<u32>(xenos::Register::VGT_MIN_VTX_INDX);

  const bool edram_fragment_shader_interlock = inputs.edram_fragment_shader_interlock;
  const u32 draw_resolution_scale_x = inputs.draw_resolution_scale_x;
  const u32 draw_resolution_scale_y = inputs.draw_resolution_scale_y;
  const PrimitiveProcessor::ProcessingResult& primitive_processing_result =
      inputs.primitive_processing_result;
  const draw_state::HostViewport& viewport_info = inputs.viewport_info;
  const xenos::reg::RB_DEPTHCONTROL normalized_depth_control = inputs.normalized_depth_control;
  const u32 normalized_color_mask = inputs.normalized_color_mask;
  const bool primitive_polygonal = inputs.primitive_polygonal;
  const u32 used_texture_mask = inputs.used_texture_mask;
  const TextureCache* texture_cache = inputs.texture_cache;

  // Overlapping render targets stay because shaders may pick one with dynamic control flow.
  xenos::reg::RB_COLOR_INFO color_infos[xenos::kMaxColorRenderTargets];
  f32 rt_clamp[4][4];
  // Both words are UINT32_MAX when no component present in the RT is written.
  u32 rt_keep_masks[4][2];
  for (u32 i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    auto color_info =
        regs.Get<xenos::reg::RB_COLOR_INFO>(xenos::reg::RB_COLOR_INFO::kRTRegisterIndices[i]);
    color_infos[i] = color_info;
    if (edram_fragment_shader_interlock) {
      RenderTargetCache::GetPSIColorClampsAndKeepMasks(
          color_info.color_format, (normalized_color_mask >> (i * 4)) & 0b1111, rt_clamp[i][0],
          rt_clamp[i][1], rt_clamp[i][2], rt_clamp[i][3], rt_keep_masks[i][0], rt_keep_masks[i][1]);
    }
  }

  // Depth and stencil are disabled when aliasing a color render target.
  bool depth_stencil_enabled =
      normalized_depth_control.stencil_enable || normalized_depth_control.z_enable;
  if (edram_fragment_shader_interlock && depth_stencil_enabled) {
    for (u32 i = 0; i < 4; ++i) {
      if (rb_depth_info.depth_base == color_infos[i].color_base &&
          (rt_keep_masks[i][0] != UINT32_MAX || rt_keep_masks[i][1] != UINT32_MAX)) {
        depth_stencil_enabled = false;
        break;
      }
    }
  }

  bool dirty = false;

  u32 flags = 0;
  if (inputs.shader_32bit_index_dma) {
    flags |= SPIRVShaderTranslator::kSysFlagVertexIndexLoad;
  }
  if (primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA ||
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA ||
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted) {
    flags |= SPIRVShaderTranslator::kSysFlagComputeOrPrimitiveVertexIndexLoad;
    if (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt32) {
      flags |= SPIRVShaderTranslator ::kSysFlagComputeOrPrimitiveVertexIndexLoad32Bit;
    }
    // Point and rectangle expansion resets only in the host strip index buffer, not guest indices.
    bool compute_or_primitive_vertex_index_reset =
        primitive_processing_result.host_primitive_reset_enabled &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kRectangleListAsTriangleStrip;
    if (compute_or_primitive_vertex_index_reset) {
      flags |= SPIRVShaderTranslator::kSysFlagComputeOrPrimitiveVertexIndexReset;
    }
  }
  if (primitive_processing_result.host_vertex_shader_type ==
      Shader::HostVertexShaderType::kTriangleDomainPatchIndexed) {
    flags |= SPIRVShaderTranslator::kSysFlagComputeMemExportPatchIndexInRegister1;
  }
  if (primitive_processing_result.host_vertex_shader_type ==
      Shader::HostVertexShaderType::kTriangleDomainCPIndexed) {
    flags |= SPIRVShaderTranslator::kSysFlagComputeMemExportTriangleCPIndexed;
  } else if (primitive_processing_result.host_vertex_shader_type ==
             Shader::HostVertexShaderType::kQuadDomainCPIndexed) {
    flags |= SPIRVShaderTranslator::kSysFlagComputeMemExportQuadCPIndexed;
  }
  if (primitive_processing_result.tessellation_mode == xenos::TessellationMode::kAdaptive &&
      (primitive_processing_result.host_vertex_shader_type ==
           Shader::HostVertexShaderType::kTriangleDomainPatchIndexed ||
       primitive_processing_result.host_vertex_shader_type ==
           Shader::HostVertexShaderType::kQuadDomainPatchIndexed)) {
    flags |= SPIRVShaderTranslator::kSysFlagComputeMemExportPatchIndexFromInvocation;
  }
  if (pa_cl_vte_cntl.vtx_xy_fmt) {
    flags |= SPIRVShaderTranslator::kSysFlagXYDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_z_fmt) {
    flags |= SPIRVShaderTranslator::kSysFlagZDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_w0_fmt) {
    flags |= SPIRVShaderTranslator::kSysFlagWNotReciprocal;
  }
  if (primitive_polygonal) {
    flags |= SPIRVShaderTranslator::kSysFlagPrimitivePolygonal;
  }
  if (draw_state::IsPrimitiveLine(regs)) {
    flags |= SPIRVShaderTranslator::kSysFlagPrimitiveLine;
  }
  flags |= static_cast<u32>(rb_surface_info.msaa_samples)
           << SPIRVShaderTranslator::kSysFlagMSAASamplesShift;
  if (rb_depth_info.depth_format == xenos::DepthRenderTargetFormat::kD24FS8) {
    flags |= SPIRVShaderTranslator::kSysFlagDepthFloat24;
  }
  xenos::CompareFunction alpha_test_function = rb_colorcontrol.alpha_test_enable
                                                   ? rb_colorcontrol.alpha_func
                                                   : xenos::CompareFunction::kAlways;
  flags |= static_cast<u32>(alpha_test_function)
           << SPIRVShaderTranslator::kSysFlagAlphaPassIfLessShift;
  if (!inputs.gamma_render_target_as_unorm16) {
    // Gamma targets convert through Xenos PWL gamma logic in shaders, not host sRGB conversion.
    for (u32 i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if (color_infos[i].color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
        flags |= SPIRVShaderTranslator::kSysFlagConvertColor0ToGamma << i;
      }
    }
  }
  if (edram_fragment_shader_interlock && depth_stencil_enabled) {
    flags |= SPIRVShaderTranslator::kSysFlagFSIDepthStencil;
    if (normalized_depth_control.z_enable) {
      flags |= static_cast<u32>(normalized_depth_control.zfunc)
               << SPIRVShaderTranslator::kSysFlagFSIDepthPassIfLessShift;
      if (normalized_depth_control.z_write_enable) {
        flags |= SPIRVShaderTranslator::kSysFlagFSIDepthWrite;
      }
    } else {
      // Stencil without depth testing always passes and leaves the stored depth unmodified.
      flags |= SPIRVShaderTranslator::kSysFlagFSIDepthPassIfLess |
               SPIRVShaderTranslator::kSysFlagFSIDepthPassIfEqual |
               SPIRVShaderTranslator::kSysFlagFSIDepthPassIfGreater;
    }
    if (normalized_depth_control.stencil_enable) {
      flags |= SPIRVShaderTranslator::kSysFlagFSIStencilTest;
    }
    // Hint that has no effect if not applicable to the shader.
    if (alpha_test_function == xenos::CompareFunction::kAlways &&
        !rb_colorcontrol.alpha_to_mask_enable) {
      flags |= SPIRVShaderTranslator::kSysFlagFSIDepthStencilEarlyWrite;
    }
  }
  dirty |= constants.flags != flags;
  constants.flags = flags;

  if (flags & (SPIRVShaderTranslator::kSysFlagVertexIndexLoad |
               SPIRVShaderTranslator::kSysFlagComputeOrPrimitiveVertexIndexLoad)) {
    dirty |=
        constants.vertex_index_load_address != primitive_processing_result.guest_index_base;
    constants.vertex_index_load_address = primitive_processing_result.guest_index_base;
  }

  u32 vertex_index_reset =
      (flags & SPIRVShaderTranslator::kSysFlagComputeOrPrimitiveVertexIndexReset)
          ? regs.Get<xenos::reg::VGT_MULTI_PRIM_IB_RESET_INDX>().reset_indx
          : 0;
  dirty |= constants.vertex_index_reset != vertex_index_reset;
  constants.vertex_index_reset = vertex_index_reset;
  dirty |= constants.compute_memexport_vertex_count != inputs.compute_memexport_vertex_count;
  constants.compute_memexport_vertex_count = inputs.compute_memexport_vertex_count;

  xenos::Endian guest_index_endian = vgt_dma_size.swap_mode;
  if (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16 &&
      guest_index_endian != xenos::Endian::kNone && guest_index_endian != xenos::Endian::k8in16) {
    guest_index_endian =
        guest_index_endian == xenos::Endian::k8in32 ? xenos::Endian::k8in16 : xenos::Endian::kNone;
  }
  xenos::Endian index_endian =
      (flags & SPIRVShaderTranslator::kSysFlagComputeOrPrimitiveVertexIndexLoad)
          ? guest_index_endian
          : primitive_processing_result.host_shader_index_endian;
  dirty |= constants.vertex_index_endian != index_endian;
  constants.vertex_index_endian = index_endian;

  dirty |= constants.line_loop_closing_index !=
           primitive_processing_result.line_loop_closing_index;
  constants.line_loop_closing_index = primitive_processing_result.line_loop_closing_index;

  dirty |= constants.vertex_base_index != vgt_indx_offset;
  constants.vertex_base_index = vgt_indx_offset;

  dirty |= constants.vertex_index_min != vgt_min_vtx_indx;
  dirty |= constants.vertex_index_max != vgt_max_vtx_indx;
  constants.vertex_index_min = vgt_min_vtx_indx;
  constants.vertex_index_max = vgt_max_vtx_indx;

  // The shader knows only the total plane count, so used user clip planes pack tightly.
  if (!pa_cl_clip_cntl.clip_disable) {
    f32* user_clip_plane_write_ptr = constants.user_clip_planes[0];
    u32 user_clip_planes_remaining = pa_cl_clip_cntl.ucp_ena;
    u32 user_clip_plane_index;
    while (rex::bit_scan_forward(user_clip_planes_remaining, &user_clip_plane_index)) {
      user_clip_planes_remaining &= ~(UINT32_C(1) << user_clip_plane_index);
      const u32 user_clip_plane_reg =
          std::to_underlying(xenos::Register::PA_CL_UCP_0_X) + user_clip_plane_index * 4;
      const f32 user_clip_plane_regs[4] = {
          regs.Get<f32>(user_clip_plane_reg),
          regs.Get<f32>(user_clip_plane_reg + 1),
          regs.Get<f32>(user_clip_plane_reg + 2),
          regs.Get<f32>(user_clip_plane_reg + 3),
      };
      if (!AreBitsEqual(std::span<const f32>(user_clip_plane_write_ptr, 4), user_clip_plane_regs)) {
        dirty = true;
        std::ranges::copy(user_clip_plane_regs, user_clip_plane_write_ptr);
      }
      user_clip_plane_write_ptr += 4;
    }
  }

  f32 tessellation_factor_min = regs.Get<f32>(xenos::Register::VGT_HOS_MIN_TESS_LEVEL) + 1.0f;
  f32 tessellation_factor_max = regs.Get<f32>(xenos::Register::VGT_HOS_MAX_TESS_LEVEL) + 1.0f;
  dirty |= constants.tessellation_factor_range_min != tessellation_factor_min;
  dirty |= constants.tessellation_factor_range_max != tessellation_factor_max;
  constants.tessellation_factor_range_min = tessellation_factor_min;
  constants.tessellation_factor_range_max = tessellation_factor_max;

  for (u32 i = 0; i < 3; ++i) {
    dirty |= constants.ndc_scale[i] != viewport_info.ndc_scale[i];
    dirty |= constants.ndc_offset[i] != viewport_info.ndc_offset[i];
    constants.ndc_scale[i] = viewport_info.ndc_scale[i];
    constants.ndc_offset[i] = viewport_info.ndc_offset[i];
  }

  if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
    auto pa_su_point_minmax = regs.Get<xenos::reg::PA_SU_POINT_MINMAX>();
    auto pa_su_point_size = regs.Get<xenos::reg::PA_SU_POINT_SIZE>();
    f32 point_vertex_diameter_min = static_cast<f32>(pa_su_point_minmax.min_size) * (2.0f / 16.0f);
    f32 point_vertex_diameter_max = static_cast<f32>(pa_su_point_minmax.max_size) * (2.0f / 16.0f);
    f32 point_constant_diameter_x = static_cast<f32>(pa_su_point_size.width) * (2.0f / 16.0f);
    f32 point_constant_diameter_y = static_cast<f32>(pa_su_point_size.height) * (2.0f / 16.0f);
    dirty |= constants.point_vertex_diameter_min != point_vertex_diameter_min;
    dirty |= constants.point_vertex_diameter_max != point_vertex_diameter_max;
    dirty |= constants.point_constant_diameter[0] != point_constant_diameter_x;
    dirty |= constants.point_constant_diameter[1] != point_constant_diameter_y;
    constants.point_vertex_diameter_min = point_vertex_diameter_min;
    constants.point_vertex_diameter_max = point_vertex_diameter_max;
    constants.point_constant_diameter[0] = point_constant_diameter_x;
    constants.point_constant_diameter[1] = point_constant_diameter_y;
    // 2 because 1 in NDC is half the viewport axis, and 0.5 turns diameter into radius.
    f32 point_screen_diameter_to_ndc_radius_x =
        static_cast<f32>(draw_resolution_scale_x) /
        static_cast<f32>(std::max(viewport_info.xy_extent[0], u32{1}));
    f32 point_screen_diameter_to_ndc_radius_y =
        static_cast<f32>(draw_resolution_scale_y) /
        static_cast<f32>(std::max(viewport_info.xy_extent[1], u32{1}));
    dirty |= constants.point_screen_diameter_to_ndc_radius[0] !=
             point_screen_diameter_to_ndc_radius_x;
    dirty |= constants.point_screen_diameter_to_ndc_radius[1] !=
             point_screen_diameter_to_ndc_radius_y;
    constants.point_screen_diameter_to_ndc_radius[0] =
        point_screen_diameter_to_ndc_radius_x;
    constants.point_screen_diameter_to_ndc_radius[1] =
        point_screen_diameter_to_ndc_radius_y;
  }

  u32 textures_resolution_scaled = 0;
  {
    u32 textures_remaining = used_texture_mask;
    u32 texture_index;
    while (rex::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      u32& texture_signs_uint = constants.texture_swizzled_signs[texture_index >> 2];
      u32 texture_signs_shift = 8 * (texture_index & 3);
      u8 texture_signs = texture_cache
                             ? texture_cache->GetActiveTextureSwizzledSigns(texture_index)
                             : static_cast<u8>(static_cast<u8>(xenos::TextureSign::kUnsigned) *
                                             static_cast<u8>(0b01010101));
      u32 texture_signs_shifted = static_cast<u32>(texture_signs) << texture_signs_shift;
      u32 texture_signs_mask = ((UINT32_C(1) << 8) - 1) << texture_signs_shift;
      dirty |= (texture_signs_uint & texture_signs_mask) != texture_signs_shifted;
      texture_signs_uint = (texture_signs_uint & ~texture_signs_mask) | texture_signs_shifted;
      textures_resolution_scaled |=
          static_cast<u32>(texture_cache &&
                           texture_cache->IsActiveTextureResolutionScaled(texture_index))
          << texture_index;
    }
  }
  dirty |= constants.textures_resolution_scaled != textures_resolution_scaled;
  constants.textures_resolution_scaled = textures_resolution_scaled;

  if (inputs.write_texture_swizzles) {
    u32 textures_remaining = used_texture_mask;
    u32 texture_index;
    while (rex::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      u32& texture_swizzles_uint = constants.texture_swizzles[texture_index >> 1];
      u32 texture_swizzle_shift = 12 * (texture_index & 1);
      u32 texture_swizzle = texture_cache
                                ? texture_cache->GetActiveTextureHostSwizzle(texture_index)
                                : inputs.default_texture_host_swizzle;
      u32 texture_swizzle_shifted = texture_swizzle << texture_swizzle_shift;
      u32 texture_swizzle_mask = ((UINT32_C(1) << 12) - 1) << texture_swizzle_shift;
      dirty |= (texture_swizzles_uint & texture_swizzle_mask) != texture_swizzle_shifted;
      texture_swizzles_uint =
          (texture_swizzles_uint & ~texture_swizzle_mask) | texture_swizzle_shifted;
    }
  }

  dirty |= constants.alpha_test_reference != rb_alpha_ref;
  constants.alpha_test_reference = rb_alpha_ref;
  u32 alpha_to_mask =
      rb_colorcontrol.alpha_to_mask_enable ? (rb_colorcontrol.value >> 24) | (UINT32_C(1) << 8) : 0;
  dirty |= constants.alpha_to_mask != alpha_to_mask;
  constants.alpha_to_mask = alpha_to_mask;

  u32 edram_tile_dwords_scaled = xenos::kEDRAMTileWidthSamples * xenos::kEDRAMTileHeightSamples *
                                 (draw_resolution_scale_x * draw_resolution_scale_y);

  if (edram_fragment_shader_interlock) {
    u32 edram_32bpp_tile_pitch_dwords_scaled =
        ((rb_surface_info.surface_pitch *
          (rb_surface_info.msaa_samples >= xenos::MSAASamples::k4X ? 2 : 1)) +
         (xenos::kEDRAMTileWidthSamples - 1)) /
        xenos::kEDRAMTileWidthSamples * edram_tile_dwords_scaled;
    dirty |= constants.edram_32bpp_tile_pitch_dwords_scaled !=
             edram_32bpp_tile_pitch_dwords_scaled;
    constants.edram_32bpp_tile_pitch_dwords_scaled = edram_32bpp_tile_pitch_dwords_scaled;
  }

  for (u32 i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    xenos::reg::RB_COLOR_INFO color_info = color_infos[i];
    // Exponent bias is in bits 20:25 of RB_COLOR_INFO.
    i32 color_exp_bias = color_info.color_exp_bias;
    if (inputs.host_render_targets &&
        ((color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16 &&
          !inputs.fixed_rg16_truncated_to_minus_1_to_1) ||
         (color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16_16_16 &&
          !inputs.fixed_rgba16_truncated_to_minus_1_to_1))) {
      // Remaps -32...32 to -1...1 by dividing by 32, losing blending correctness for full range.
      color_exp_bias -= 5;
    }
    const f32 color_exp_bias_scale =
        std::bit_cast<f32>(UINT32_C(0x3F800000) + (color_exp_bias << 23));
    dirty |= constants.color_exp_bias[i] != color_exp_bias_scale;
    constants.color_exp_bias[i] = color_exp_bias_scale;
    if (edram_fragment_shader_interlock) {
      dirty |= constants.edram_rt_keep_mask[i][0] != rt_keep_masks[i][0];
      constants.edram_rt_keep_mask[i][0] = rt_keep_masks[i][0];
      dirty |= constants.edram_rt_keep_mask[i][1] != rt_keep_masks[i][1];
      constants.edram_rt_keep_mask[i][1] = rt_keep_masks[i][1];
      if (rt_keep_masks[i][0] != UINT32_MAX || rt_keep_masks[i][1] != UINT32_MAX) {
        u32 rt_base_dwords_scaled = color_info.color_base * edram_tile_dwords_scaled;
        dirty |= constants.edram_rt_base_dwords_scaled[i] != rt_base_dwords_scaled;
        constants.edram_rt_base_dwords_scaled[i] = rt_base_dwords_scaled;
        u32 format_flags = RenderTargetCache::AddPSIColorFormatFlags(color_info.color_format);
        dirty |= constants.edram_rt_format_flags[i] != format_flags;
        constants.edram_rt_format_flags[i] = format_flags;
        u32 blend_factors_ops =
            regs[xenos::reg::RB_BLENDCONTROL::kRTRegisterIndices[i]] & 0x1FFF1FFF;
        dirty |= constants.edram_rt_blend_factors_ops[i] != blend_factors_ops;
        constants.edram_rt_blend_factors_ops[i] = blend_factors_ops;
        // Float comparisons are avoided because NaN would always set the dirty flag.
        dirty |= !AreBitsEqual(constants.edram_rt_clamp[i], rt_clamp[i]);
        std::ranges::copy(rt_clamp[i], constants.edram_rt_clamp[i]);
      }
    }
  }

  if (edram_fragment_shader_interlock) {
    u32 depth_base_dwords_scaled = rb_depth_info.depth_base * edram_tile_dwords_scaled;
    dirty |= constants.edram_depth_base_dwords_scaled != depth_base_dwords_scaled;
    constants.edram_depth_base_dwords_scaled = depth_base_dwords_scaled;

    // Non polygons use the front offset enabled by POLY_OFFSET_PARA_ENABLED, polygons use both.
    f32 poly_offset_front_scale = 0.0f, poly_offset_front_offset = 0.0f;
    f32 poly_offset_back_scale = 0.0f, poly_offset_back_offset = 0.0f;
    if (primitive_polygonal) {
      if (pa_su_sc_mode_cntl.poly_offset_front_enable) {
        poly_offset_front_scale = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_FRONT_OFFSET);
      }
      if (pa_su_sc_mode_cntl.poly_offset_back_enable) {
        poly_offset_back_scale = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_BACK_SCALE);
        poly_offset_back_offset = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_BACK_OFFSET);
      }
    } else {
      if (pa_su_sc_mode_cntl.poly_offset_para_enable) {
        poly_offset_front_scale = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset = regs.Get<f32>(xenos::Register::PA_SU_POLY_OFFSET_FRONT_OFFSET);
        poly_offset_back_scale = poly_offset_front_scale;
        poly_offset_back_offset = poly_offset_front_offset;
      }
    }
    // Non square resolution scaling takes the max scale, as extra bias beats Z fighting.
    f32 poly_offset_scale_factor =
        xenos::kPolygonOffsetScaleSubpixelUnit *
        static_cast<f32>(std::max(draw_resolution_scale_x, draw_resolution_scale_y));
    poly_offset_front_scale *= poly_offset_scale_factor;
    poly_offset_back_scale *= poly_offset_scale_factor;
    dirty |= constants.edram_poly_offset_front_scale != poly_offset_front_scale;
    constants.edram_poly_offset_front_scale = poly_offset_front_scale;
    dirty |= constants.edram_poly_offset_front_offset != poly_offset_front_offset;
    constants.edram_poly_offset_front_offset = poly_offset_front_offset;
    dirty |= constants.edram_poly_offset_back_scale != poly_offset_back_scale;
    constants.edram_poly_offset_back_scale = poly_offset_back_scale;
    dirty |= constants.edram_poly_offset_back_offset != poly_offset_back_offset;
    constants.edram_poly_offset_back_offset = poly_offset_back_offset;

    if (depth_stencil_enabled && normalized_depth_control.stencil_enable) {
      u32 stencil_front_reference_masks = rb_stencilrefmask.value & 0xFFFFFF;
      dirty |=
          constants.edram_stencil_front_reference_masks != stencil_front_reference_masks;
      constants.edram_stencil_front_reference_masks = stencil_front_reference_masks;
      u32 stencil_func_ops = (normalized_depth_control.value >> 8) & ((1 << 12) - 1);
      dirty |= constants.edram_stencil_front_func_ops != stencil_func_ops;
      constants.edram_stencil_front_func_ops = stencil_func_ops;

      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        u32 stencil_back_reference_masks = rb_stencilrefmask_bf.value & 0xFFFFFF;
        dirty |=
            constants.edram_stencil_back_reference_masks != stencil_back_reference_masks;
        constants.edram_stencil_back_reference_masks = stencil_back_reference_masks;
        u32 stencil_func_ops_bf = (normalized_depth_control.value >> 20) & ((1 << 12) - 1);
        dirty |= constants.edram_stencil_back_func_ops != stencil_func_ops_bf;
        constants.edram_stencil_back_func_ops = stencil_func_ops_bf;
      } else {
        dirty |= !std::ranges::equal(constants.edram_stencil_back,
                                     constants.edram_stencil_front);
        std::memcpy(constants.edram_stencil_back, constants.edram_stencil_front,
                    2 * sizeof(u32));
      }
    }

    dirty |=
        constants.edram_blend_constant[0] != regs.Get<f32>(xenos::Register::RB_BLEND_RED);
    constants.edram_blend_constant[0] = regs.Get<f32>(xenos::Register::RB_BLEND_RED);
    dirty |=
        constants.edram_blend_constant[1] != regs.Get<f32>(xenos::Register::RB_BLEND_GREEN);
    constants.edram_blend_constant[1] = regs.Get<f32>(xenos::Register::RB_BLEND_GREEN);
    dirty |=
        constants.edram_blend_constant[2] != regs.Get<f32>(xenos::Register::RB_BLEND_BLUE);
    constants.edram_blend_constant[2] = regs.Get<f32>(xenos::Register::RB_BLEND_BLUE);
    dirty |=
        constants.edram_blend_constant[3] != regs.Get<f32>(xenos::Register::RB_BLEND_ALPHA);
    constants.edram_blend_constant[3] = regs.Get<f32>(xenos::Register::RB_BLEND_ALPHA);
  }

  return dirty;
}

}  // namespace rex::gpu
