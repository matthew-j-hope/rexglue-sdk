/**
 * @file        gpu/xenos/host/webgpu/webgpu_presenter.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/host/webgpu/webgpu_presenter.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include <rex/logging/log_category.h>
#include <rex/platform.h>

#include "gpu/xenos/host/frame_capture.h"
#include "gpu/xenos/host/surface.h"
#include "gpu/xenos/host/webgpu/webgpu_provider.h"

namespace rex::gpu::webgpu {

namespace {

// Draws the guest output into a pixel rectangle of the render target, sampled bilinearly. The
// rectangle may extend past the render target (overscan cutoff), which the rasterizer clips; a
// WebGPU viewport must stay inside the attachment, so the rectangle is not a viewport.
constexpr char kGuestOutputShader[] = R"(
struct Constants {
  rect: vec4f,
  target_size_inv_2: vec2f,
  padding: vec2f,
};
@group(0) @binding(0) var<uniform> constants: Constants;
@group(0) @binding(1) var guest_output: texture_2d<f32>;
@group(0) @binding(2) var guest_output_sampler: sampler;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) texcoord: vec2f,
};

@vertex fn vs(@builtin(vertex_index) index: u32) -> VertexOutput {
  let corner = vec2f(f32(index & 1u), f32(index >> 1u));
  let pixel = constants.rect.xy + corner * constants.rect.zw;
  var output: VertexOutput;
  output.position = vec4f(pixel.x * constants.target_size_inv_2.x - 1.0,
                          1.0 - pixel.y * constants.target_size_inv_2.y, 0.0, 1.0);
  output.texcoord = corner;
  return output;
}

@fragment fn fs(input: VertexOutput) -> @location(0) vec4f {
  return vec4f(textureSample(guest_output, guest_output_sampler, input.texcoord).rgb, 1.0);
}

// The Vulkan and D3D12 presenters' 16x16 table, about +-0.5 of an 8-bit step, indexed by the pixel
// relative to the corner of the guest output.
const kDither = array<f32, 256>(
    -0.0010033701546490192, 0.000880821084138006, 0.0016927083488553762, -0.0015548407100141048, 0.001279105432331562, -0.0006050858064554632, 0.0010646446608006954, -0.0013863358180969954,
    0.0013556985650211573, 0.0005131740472279489, 0.0012178309261798859, -0.001600796589627862, 0.0005897671799175441, -0.0002833946200553328, 0.0011106005404144526, -0.0014169730711728334,
    0.0014476103242486715, -0.000543811300303787, 0.0001302083401242271, -0.0012025122996419668, 0.0004365808854345232, -0.0010493260342627764, 0.0006204044329933822, -0.00048253676504828036,
    0.0018765318673104048, -0.0010952819138765335, -9.95710797724314e-05, -0.000528492673765868, 0.0014322916977107525, -0.001937806373462081, -0.0006969975656829774, 3.829656998277642e-05,
    0.0007123161922208965, -0.0013097426854074001, 0.0010952819138765335, -0.0002987132465932518, 0.0017539828550070524, -0.0016773897223174572, 0.0014782475773245096, -3.829656998277642e-05,
    0.0007889093249104917, -0.0018305759876966476, 0.0002987132465932518, 0.0009880515281111002, -0.0011718750465661287, 0.00017616421973798424, 0.0016467524692416191, -0.001585477963089943,
    0.00034466912620700896, 0.0018612132407724857, -0.0017693014815449715, -0.0008655024576000869, 0.000896139710675925, 0.0001608455932000652, -0.0009267769637517631, -0.0015242034569382668,
    -0.0006510416860692203, 0.001294424058869481, -0.0008042279514484107, -0.0014629289507865906, 0.0017999387346208096, -0.0008501838310621679, 0.0008501838310621679, -0.00045189951197244227,
    -0.0010646446608006954, -0.00014552696666214615, 0.00023743872588966042, 0.0014169730711728334, -0.0005897671799175441, -0.00019148284627590328, 0.001600796589627862, 0.0010186887811869383,
    0.00040594363235868514, -0.00020680147281382233, 0.001585477963089943, 0.0006510416860692203, -6.893382669659331e-05, 0.0004212622588966042, -0.0016467524692416191, 0.0013710171915590763,
    0.0009267769637517631, -0.0006663603126071393, 0.0011871936731040478, -0.0014476103242486715, 0.0005744485533796251, -0.0018918504938483238, 0.0007582720718346536, -0.001294424058869481,
    0.001922487746924162, -0.0016620710957795382, -0.0010340074077248573, -0.0004978554206900299, -0.0018612132407724857, 0.0012025122996419668, -0.0003293504996690899, -0.0013710171915590763,
    0.0016314338427037, -0.0018458946142345667, 0.0007276348187588155, -0.0009114583372138441, 0.0018152573611587286, -0.0011412377934902906, -0.00037530637928284705, 9.95710797724314e-05,
    -0.0007429534452967346, 0.0011718750465661287, 6.893382669659331e-05, 0.0014935662038624287, 0.0009727328433655202, -0.0009574142168276012, 0.001937806373462081, 0.000528492673765868,
    5.361519652069546e-05, -0.001248468179255724, -0.00026807599351741374, 0.0015395220834761858, -7.65931417845422e-06, 0.00031403187313117087, 0.0013403799384832382, -0.0017539828550070524,
    0.0004978554206900299, -0.0011871936731040478, 0.0007735906983725727, -0.0013403799384832382, 0.00026807599351741374, -0.0014782475773245096, -0.0001302083401242271, -0.0007735906983725727,
    0.0013097426854074001, 0.0003906250058207661, 0.0009574142168276012, -0.0004672181385103613, -0.0015395220834761858, 0.0010340074077248573, -0.0006816789391450584, 0.0016773897223174572,
    0.0010033701546490192, -0.0004212622588966042, 0.0017846201080828905, -0.00023743872588966042, -0.0006204044329933822, 0.0016620710957795382, 0.0008348652045242488, -0.0017233456019312143,
    -0.0010799632873386145, 0.0017693014815449715, -0.0007889093249104917, -0.0017846201080828905, 0.0006816789391450584, -0.0009880515281111002, -0.0013250613119453192, -0.00017616421973798424,
    -0.0015088848304003477, 0.0003293504996690899, -0.001953125, 0.0006663603126071393, -0.001616115216165781, 0.0011565564200282097, 0.00045189951197244227, -0.0004365808854345232,
    0.00019148284627590328, -0.0014935662038624287, 0.0011412377934902906, 8.425245323451236e-05, 0.0018918504938483238, 0.0014016544446349144, 0.000559129926841706, 0.00011488970631035045,
    0.001263786805793643, -0.0005744485533796251, -0.0009727328433655202, 0.0013250613119453192, 0.00022212009935174137, -0.0007582720718346536, -0.0013556985650211573, 0.0014629289507865906,
    0.0008655024576000869, -0.000359987752744928, 0.000543811300303787, -0.0011259191669523716, -0.0002527573669794947, -0.000559129926841706, -0.0018152573611587286, 0.0017233456019312143,
    -0.0011565564200282097, 0.0007429534452967346, 0.0015701593365520239, -0.00011488970631035045, -0.0012178309261798859, 0.0018305759876966476, 2.297794162586797e-05, -0.001922487746924162,
    0.0017386642284691334, -0.0007123161922208965, 0.0015548407100141048, -0.0017080269753932953, 0.001233149552717805, 0.00020680147281382233, 0.0010493260342627764, -0.0007276348187588155,
    -0.0016314338427037, -0.00031403187313117087, 0.00048253676504828036, -0.0017999387346208096, 0.0009420955902896821, -0.00034466912620700896, 0.0006969975656829774, -0.0010186887811869383,
    -0.0015701593365520239, -2.297794162586797e-05, -0.001279105432331562, 0.0008042279514484107, -0.000896139710675925, -0.0014322916977107525, 0.0006050858064554632, -8.425245323451236e-05,
    0.0009114583372138441, 0.001953125, -0.0014016544446349144, -0.0006357230595313013, 0.0015088848304003477, -0.0008195465779863298, 0.001248468179255724, 0.0002527573669794947,
    0.0015242034569382668, 0.0011259191669523716, 0.000359987752744928, -0.0003906250058207661, 0.0019071691203862429, 0.0013863358180969954, -0.0011106005404144526, 0.001616115216165781,
    -0.000880821084138006, 0.00014552696666214615, 0.0010799632873386145, -5.361519652069546e-05, 0.0002833946200553328, -0.0016927083488553762, -0.001263786805793643, -0.0005131740472279489,
    -0.0001608455932000652, -0.0018765318673104048, -0.0008348652045242488, 0.0006357230595313013, 7.65931417845422e-06, -0.0019071691203862429, -0.00022212009935174137, 0.00037530637928284705,
    -0.0017386642284691334, -0.00040594363235868514, -0.001233149552717805, 0.0017080269753932953, -0.0009420955902896821, 0.0008195465779863298, 0.0018458946142345667, 0.0004672181385103613,
);

@fragment fn fs_dither(input: VertexOutput) -> @location(0) vec4f {
  let rgb = textureSample(guest_output, guest_output_sampler, input.texcoord).rgb;
  let pixel = bitcast<vec2u>(vec2i(input.position.xy) - vec2i(constants.rect.xy)) & vec2u(15u);
  return vec4f(saturate(rgb + kDither[pixel.y * 16u + pixel.x]), 1.0);
}
)";

struct GuestOutputConstants {
  f32 rect[4];
  f32 target_size_inv_2[2];
  f32 padding[2];
};

}  // namespace

WebGPUPresenter::~WebGPUPresenter() {
  if (surface_) {
    surface_.Unconfigure();
  }
}

std::unique_ptr<WebGPUPresenter> WebGPUPresenter::Create(
    HostGPULossCallback host_gpu_loss_callback, const XenosGraphicsDriverBase& driver,
    const WebGPUProvider& provider) {
  auto presenter =
      std::make_unique<WebGPUPresenter>(Key{}, std::move(host_gpu_loss_callback), driver, provider);
  if (!presenter->InitializeSurfaceIndependent()) {
    return nullptr;
  }
  return presenter;
}

bool WebGPUPresenter::InitializeSurfaceIndependent() {
  const wgpu::Device& device = provider_.GetDevice();

  guest_output_module_ = provider_.CreateWGSLModule("guest output", kGuestOutputShader);

  std::array<wgpu::BindGroupLayoutEntry, 3> entries{};
  entries[0].binding = 0;
  entries[0].visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
  entries[0].buffer.type = wgpu::BufferBindingType::Uniform;
  entries[1].binding = 1;
  entries[1].visibility = wgpu::ShaderStage::Fragment;
  entries[1].texture.sampleType = wgpu::TextureSampleType::Float;
  entries[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
  entries[2].binding = 2;
  entries[2].visibility = wgpu::ShaderStage::Fragment;
  entries[2].sampler.type = wgpu::SamplerBindingType::Filtering;
  wgpu::BindGroupLayoutDescriptor bind_group_layout_descriptor{};
  bind_group_layout_descriptor.entryCount = entries.size();
  bind_group_layout_descriptor.entries = entries.data();
  guest_output_bind_group_layout_ = device.CreateBindGroupLayout(&bind_group_layout_descriptor);

  wgpu::PipelineLayoutDescriptor pipeline_layout_descriptor{};
  pipeline_layout_descriptor.bindGroupLayoutCount = 1;
  pipeline_layout_descriptor.bindGroupLayouts = &guest_output_bind_group_layout_;
  guest_output_pipeline_layout_ = device.CreatePipelineLayout(&pipeline_layout_descriptor);

  wgpu::SamplerDescriptor sampler_descriptor{};
  sampler_descriptor.magFilter = wgpu::FilterMode::Linear;
  sampler_descriptor.minFilter = wgpu::FilterMode::Linear;
  guest_output_sampler_ = device.CreateSampler(&sampler_descriptor);

  wgpu::BufferDescriptor constants_descriptor{};
  constants_descriptor.size = sizeof(GuestOutputConstants);
  constants_descriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
  guest_output_constants_ = device.CreateBuffer(&constants_descriptor);

  return InitializeCommonSurfaceIndependent();
}

gpu::Surface::TypeFlags WebGPUPresenter::GetSupportedSurfaceTypes() const {
#if REX_PLATFORM_WIN32
  return gpu::Surface::kTypeFlagWin32HWND;
#else
  return 0;
#endif
}

Presenter::SurfacePaintConnectResult WebGPUPresenter::ConnectOrReconnectPaintingToSurfaceFromUIThread(
    gpu::Surface& new_surface, u32 new_surface_width, u32 new_surface_height, bool was_paintable,
    bool& is_vsync_implicit_out) {
  is_vsync_implicit_out = false;

  if (connected_surface_ != &new_surface || !surface_) {
    if (surface_) {
      surface_.Unconfigure();
      surface_ = nullptr;
    }
    connected_surface_ = nullptr;
    wgpu::SurfaceDescriptor surface_descriptor{};
#if REX_PLATFORM_WIN32
    if (new_surface.GetType() != gpu::Surface::kTypeIndexWin32HWND) {
      return SurfacePaintConnectResult::kFailureSurfaceUnusable;
    }
    auto& native_surface = static_cast<gpu::NativeSurface&>(new_surface);
    wgpu::SurfaceSourceWindowsHWND hwnd_source{};
    hwnd_source.hinstance = native_surface.GetHINSTANCE();
    hwnd_source.hwnd = native_surface.GetHWND();
    surface_descriptor.nextInChain = &hwnd_source;
#else
    return SurfacePaintConnectResult::kFailureSurfaceUnusable;
#endif
    surface_ = provider_.GetInstance().CreateSurface(&surface_descriptor);
    if (!surface_) {
      REXGPU_ERROR("WebGPUPresenter: failed to create the surface");
      return SurfacePaintConnectResult::kFailureSurfaceUnusable;
    }
    connected_surface_ = &new_surface;
    surface_format_ = wgpu::TextureFormat::Undefined;
  }

  wgpu::SurfaceCapabilities capabilities;
  if (surface_.GetCapabilities(provider_.GetAdapter(), &capabilities) != wgpu::Status::Success ||
      capabilities.formatCount == 0) {
    REXGPU_ERROR("WebGPUPresenter: the surface has no capabilities for the adapter");
    return SurfacePaintConnectResult::kFailureSurfaceUnusable;
  }
  wgpu::TextureFormat format = capabilities.formats[0];
  for (size_t i = 0; i < capabilities.formatCount; ++i) {
    if (capabilities.formats[i] == wgpu::TextureFormat::BGRA8Unorm) {
      format = wgpu::TextureFormat::BGRA8Unorm;
      break;
    }
    if (capabilities.formats[i] == wgpu::TextureFormat::RGBA8Unorm) {
      format = wgpu::TextureFormat::RGBA8Unorm;
    }
  }
  auto has_present_mode = [&capabilities](wgpu::PresentMode mode) {
    return std::find(capabilities.presentModes,
                     capabilities.presentModes + capabilities.presentModeCount,
                     mode) != capabilities.presentModes + capabilities.presentModeCount;
  };
  wgpu::PresentMode present_mode = wgpu::PresentMode::Fifo;
  if (!GetPaintConnectionVsync()) {
    if (has_present_mode(wgpu::PresentMode::Mailbox)) {
      present_mode = wgpu::PresentMode::Mailbox;
    } else if (provider_.GetSettings().allow_present_mode_immediate.Get() &&
               has_present_mode(wgpu::PresentMode::Immediate)) {
      present_mode = wgpu::PresentMode::Immediate;
    }
  }
  wgpu::TextureUsage usage = wgpu::TextureUsage::RenderAttachment;
  if (capabilities.usages & wgpu::TextureUsage::CopySrc) {
    usage |= wgpu::TextureUsage::CopySrc;
  }

  if (was_paintable && format == surface_format_ && present_mode == surface_present_mode_ &&
      new_surface_width == surface_width_ && new_surface_height == surface_height_) {
    return SurfacePaintConnectResult::kSuccessUnchanged;
  }

  wgpu::SurfaceConfiguration configuration{};
  configuration.device = provider_.GetDevice();
  configuration.format = format;
  configuration.usage = usage;
  configuration.width = new_surface_width;
  configuration.height = new_surface_height;
  configuration.presentMode = present_mode;
  configuration.alphaMode = wgpu::CompositeAlphaMode::Opaque;
  if (std::find(capabilities.alphaModes, capabilities.alphaModes + capabilities.alphaModeCount,
                wgpu::CompositeAlphaMode::Opaque) ==
      capabilities.alphaModes + capabilities.alphaModeCount) {
    configuration.alphaMode = wgpu::CompositeAlphaMode::Auto;
  }
  surface_.Configure(&configuration);
  surface_format_ = format;
  surface_usage_ = usage;
  surface_present_mode_ = present_mode;
  surface_width_ = new_surface_width;
  surface_height_ = new_surface_height;
  REXGPU_INFO("WebGPUPresenter: Created {}x{} surface with format {}, present mode {}",
              new_surface_width, new_surface_height, static_cast<u32>(format),
              static_cast<u32>(present_mode));
  return SurfacePaintConnectResult::kSuccess;
}

void WebGPUPresenter::DriverDisconnectPaintingFromSurface() {
  if (surface_) {
    surface_.Unconfigure();
    surface_ = nullptr;
  }
  connected_surface_ = nullptr;
  surface_format_ = wgpu::TextureFormat::Undefined;
  surface_width_ = 0;
  surface_height_ = 0;
}

bool WebGPUPresenter::DriverRefreshGuestOutput(
    u32 mailbox_index, u32 frontbuffer_width, u32 frontbuffer_height,
    rex::MoveOnlyFunction<bool(GuestOutputRefreshContext& context)> refresher,
    bool& is_8bpc_out) {
  GuestOutputTexture& output = guest_output_textures_[mailbox_index];
  if (!output.texture || output.width != frontbuffer_width ||
      output.height != frontbuffer_height) {
    wgpu::TextureDescriptor descriptor{};
    descriptor.label = "guest output";
    descriptor.size = {frontbuffer_width, frontbuffer_height, 1};
    descriptor.format = kGuestOutputFormat;
    descriptor.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst |
                       wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::RenderAttachment;
    // A paint holding the previous texture keeps it alive until it is done.
    output.texture = provider_.GetDevice().CreateTexture(&descriptor);
    output.width = frontbuffer_width;
    output.height = frontbuffer_height;
  }
  WebGPUGuestOutputRefreshContext context(is_8bpc_out, output.texture);
  return refresher(context);
}

wgpu::RenderPipeline WebGPUPresenter::GetGuestOutputPipeline(wgpu::TextureFormat format,
                                                             bool dither) {
  wgpu::RenderPipeline& pipeline = guest_output_pipelines_[dither];
  if (pipeline && guest_output_pipeline_formats_[dither] == format) {
    return pipeline;
  }
  wgpu::ColorTargetState color_target{};
  color_target.format = format;
  wgpu::FragmentState fragment{};
  fragment.module = guest_output_module_;
  fragment.entryPoint = dither ? "fs_dither" : "fs";
  fragment.targetCount = 1;
  fragment.targets = &color_target;
  wgpu::RenderPipelineDescriptor descriptor{};
  descriptor.label = "guest output";
  descriptor.layout = guest_output_pipeline_layout_;
  descriptor.vertex.module = guest_output_module_;
  descriptor.vertex.entryPoint = "vs";
  descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleStrip;
  descriptor.fragment = &fragment;
  pipeline = provider_.GetDevice().CreateRenderPipeline(&descriptor);
  guest_output_pipeline_formats_[dither] = format;
  return pipeline;
}

void WebGPUPresenter::CaptureFrame(const wgpu::Texture& texture, u32 width, u32 height,
                                   wgpu::CommandEncoder& encoder, wgpu::Buffer& buffer_out,
                                   u32& row_pitch_out) {
  row_pitch_out = (width * 4 + 255) & ~u32(255);
  wgpu::BufferDescriptor descriptor{};
  descriptor.label = "frame capture";
  descriptor.size = u64(row_pitch_out) * height;
  descriptor.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
  buffer_out = provider_.GetDevice().CreateBuffer(&descriptor);
  wgpu::TexelCopyTextureInfo source{};
  source.texture = texture;
  wgpu::TexelCopyBufferInfo destination{};
  destination.buffer = buffer_out;
  destination.layout.bytesPerRow = row_pitch_out;
  destination.layout.rowsPerImage = height;
  wgpu::Extent3D size = {width, height, 1};
  encoder.CopyTextureToBuffer(&source, &destination, &size);
}

Presenter::PaintResult WebGPUPresenter::DriverPaintAndPresent(bool execute_ui_drawers) {
  if (provider_.IsDeviceLost()) {
    return PaintResult::kGPULostResponsible;
  }
  if (!surface_ || surface_format_ == wgpu::TextureFormat::Undefined) {
    return PaintResult::kNotPresentedConnectionOutdated;
  }

  wgpu::SurfaceTexture surface_texture;
  surface_.GetCurrentTexture(&surface_texture);
  bool suboptimal = false;
  switch (surface_texture.status) {
    case wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal:
      break;
    case wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal:
      suboptimal = true;
      break;
    case wgpu::SurfaceGetCurrentTextureStatus::Timeout:
      return PaintResult::kNotPresented;
    case wgpu::SurfaceGetCurrentTextureStatus::Outdated:
    case wgpu::SurfaceGetCurrentTextureStatus::Lost:
      return PaintResult::kNotPresentedConnectionOutdated;
    default:
      return provider_.IsDeviceLost() ? PaintResult::kGPULostResponsible
                                      : PaintResult::kNotPresented;
  }
  const wgpu::Texture& target = surface_texture.texture;
  const u32 target_width = target.GetWidth();
  const u32 target_height = target.GetHeight();

  const wgpu::Device& device = provider_.GetDevice();
  wgpu::CommandEncoder encoder = device.CreateCommandEncoder();

  wgpu::RenderPassColorAttachment color_attachment{};
  color_attachment.view = target.CreateView();
  color_attachment.loadOp = wgpu::LoadOp::Clear;
  color_attachment.storeOp = wgpu::StoreOp::Store;
  color_attachment.clearValue = {0.0, 0.0, 0.0, 1.0};
  wgpu::RenderPassDescriptor pass_descriptor{};
  pass_descriptor.colorAttachmentCount = 1;
  pass_descriptor.colorAttachments = &color_attachment;
  wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&pass_descriptor);

  GuestOutputProperties properties;
  GuestOutputPaintConfig paint_config;
  wgpu::Texture guest_output;
  {
    u32 mailbox_index;
    std::unique_lock<std::mutex> consumer_lock(
        ConsumeGuestOutput(mailbox_index, &properties, &paint_config));
    if (mailbox_index != UINT32_MAX) {
      guest_output = guest_output_textures_[mailbox_index].texture;
    }
  }
  if (guest_output) {
    const u32 max_size = provider_.GetLimits().maxTextureDimension2D;
    GuestOutputPaintFlow flow = GetGuestOutputPaintFlow(properties, target_width, target_height,
                                                        max_size, max_size, paint_config);
    if (flow.has_effect) {
      // The letterbox is already black from the clear.
      GuestOutputConstants constants{};
      constants.rect[0] = static_cast<f32>(flow.output_x);
      constants.rect[1] = static_cast<f32>(flow.output_y);
      constants.rect[2] = static_cast<f32>(flow.effect_output_size.first);
      constants.rect[3] = static_cast<f32>(flow.effect_output_size.second);
      constants.target_size_inv_2[0] = 2.0f / static_cast<f32>(target_width);
      constants.target_size_inv_2[1] = 2.0f / static_cast<f32>(target_height);
      provider_.GetQueue().WriteBuffer(guest_output_constants_, 0, &constants, sizeof(constants));
      std::array<wgpu::BindGroupEntry, 3> entries{};
      entries[0].binding = 0;
      entries[0].buffer = guest_output_constants_;
      entries[0].size = sizeof(constants);
      entries[1].binding = 1;
      entries[1].textureView = guest_output.CreateView();
      entries[2].binding = 2;
      entries[2].sampler = guest_output_sampler_;
      wgpu::BindGroupDescriptor bind_group_descriptor{};
      bind_group_descriptor.layout = guest_output_bind_group_layout_;
      bind_group_descriptor.entryCount = entries.size();
      bind_group_descriptor.entries = entries.data();
      wgpu::BindGroup bind_group = device.CreateBindGroup(&bind_group_descriptor);
      pass.SetPipeline(GetGuestOutputPipeline(
          surface_format_, flow.effect == GuestOutputPaintEffect::kBilinearDither));
      pass.SetBindGroup(0, bind_group);
      pass.Draw(4);
    }
  }

  if (execute_ui_drawers) {
    WebGPUOverlayDrawContext overlay_context(*this, target_width, target_height, pass,
                                             surface_format_, paint_index_);
    ExecuteOverlayLayersFromUIThread(overlay_context);
  }
  pass.End();
  ++paint_index_;

  wgpu::Buffer capture_buffer;
  u32 capture_row_pitch = 0;
  if (FrameCapture::Get().BeginFrame() && (surface_usage_ & wgpu::TextureUsage::CopySrc)) {
    CaptureFrame(target, target_width, target_height, encoder, capture_buffer, capture_row_pitch);
  }

  wgpu::CommandBuffer commands = encoder.Finish();
  provider_.GetQueue().Submit(1, &commands);
  const wgpu::Status present_status = surface_.Present();

  if (capture_buffer) {
    bool mapped = false;
    provider_.Wait(capture_buffer.MapAsync(
        wgpu::MapMode::Read, 0, capture_buffer.GetSize(), wgpu::CallbackMode::WaitAnyOnly,
        [&mapped](wgpu::MapAsyncStatus status, wgpu::StringView) {
          mapped = status == wgpu::MapAsyncStatus::Success;
        }));
    if (mapped) {
      const u8* pixels =
          static_cast<const u8*>(capture_buffer.GetConstMappedRange(0, capture_buffer.GetSize()));
      if (surface_format_ == wgpu::TextureFormat::BGRA8Unorm) {
        FrameCapture::Get().Write(pixels, target_width, target_height, capture_row_pitch);
      } else {
        // The capture files are BGRA.
        std::vector<u8> bgra(size_t(target_width) * target_height * 4);
        for (u32 y = 0; y < target_height; ++y) {
          const u8* source = pixels + size_t(y) * capture_row_pitch;
          u8* dest = bgra.data() + size_t(y) * target_width * 4;
          for (u32 x = 0; x < target_width; ++x) {
            dest[x * 4 + 0] = source[x * 4 + 2];
            dest[x * 4 + 1] = source[x * 4 + 1];
            dest[x * 4 + 2] = source[x * 4 + 0];
            dest[x * 4 + 3] = source[x * 4 + 3];
          }
        }
        FrameCapture::Get().Write(bgra.data(), target_width, target_height, target_width * 4);
      }
      capture_buffer.Unmap();
    }
  }

  if (present_status != wgpu::Status::Success) {
    return provider_.IsDeviceLost() ? PaintResult::kGPULostResponsible
                                    : PaintResult::kNotPresentedConnectionOutdated;
  }
  return suboptimal ? PaintResult::kPresentedSuboptimal : PaintResult::kPresented;
}

}  // namespace rex::gpu::webgpu
