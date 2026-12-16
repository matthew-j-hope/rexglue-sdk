/**
 * @file        gpu/xenos/host/webgpu/webgpu_settings.h
 * @brief       Settings of the WebGPU driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/platform.h>
#include <rex/setting.h>
#include <rex/types.h>

namespace rex::gpu::webgpu {

/** The WebGPU graphics driver owns one. */
class WebGPUSettings : public SettingOwner {
 public:
  WebGPUSettings() : SettingOwner("gpu.webgpu") {}

  REX_SETTING(std::string, backend, "vulkan",
              "Dawn backend: vulkan or d3d12 (Windows), empty for Dawn's choice",
              Allowed("", "vulkan", "d3d12"), kInitOnly);
  REX_SETTING(bool, validation, false, "Enable Dawn backend validation (slow)", kInitOnly);
  REX_SETTING(i32, test_device_lost_at, 0,
              "Testing: destroy the device at this swap, as if it were lost (0: never). In the "
              "browser the page then reloads.",
              kInitOnly);
  REX_SETTING(bool, async_pipelines, false,
              "Create render pipelines in the background and skip their draws until ready. Read "
              "at each pipeline creation, so a title can turn it on once past start-up draws it "
              "must not lose (Kinect Party's Kinect start-up waits forever on a skipped one)");
  REX_SETTING(bool, texture_compression_bc, true,
              "Use BC (DXT) textures where the adapter has them; false decompresses every "
              "compressed texture, as on GPUs without them (most phones)",
              kInitOnly);
  REX_SETTING(std::string, pipeline_list, "",
              "Pipeline list to create in the background at start-up, so the title's first use "
              "finds them ready (tools/web/build_pipeline_list.py makes it from "
              "pipeline_list_record logs)",
              kInitOnly);
  REX_SETTING(i32, pipeline_list_parallel, 4,
              "Pipelines from the pipeline list compiling at once: Chrome's GPU process works "
              "through creations in order: all at once held start-up for 10 s, 4 was best in Chrome",
              Range{1, 64});
  REX_SETTING(bool, pipeline_list_record, false,
              "Log each new pipeline as a PIPELIST line for a pipeline list", kInitOnly);
  REX_SETTING(bool, memexport_readback_deferred, false,
              "Memexport readback: at guest sync points, deliver the readbacks that are done and "
              "leave the rest for a later one (at most 2 frames late, and all before the command "
              "processor idles) instead of waiting for the GPU. The guest may see memexport "
              "results a frame late",
              kInitOnly);
  REX_SETTING(bool, profile, !REX_PLATFORM_EMSCRIPTEN,
              "Time the command processor's work by section and log it every 600 swaps (each "
              "clock read is a call out to JS in the browser, about 5% of the thread there)",
              kInitOnly);
  REX_SETTING(bool, web_canvas, true,
              "Browser: present each frame through a WebGPU canvas and hand it to the page as an "
              "ImageBitmap (no copy through the CPU). Off: read the frame back into wasm memory "
              "(rex_webgpu_frame)",
              kInitOnly);
  REX_SETTING(bool, use_dxc, false,
              "Compile D3D12 shaders with DXC, which needs dxcompiler.dll and dxil.dll next to the "
              "executable; FXC otherwise",
              kInitOnly);
  REX_SETTING(i32, verify_shared_memory, 0,
              "Every this many swaps, read the shared memory back and compare the valid pages "
              "with guest memory (debugging, slow); 0 disables",
              Range{0, 100000}, kInitOnly);
  REX_SETTING(i32, present_render_target, 0,
              "Debugging: present a render target instead of the front buffer: 1 the source of "
              "the resolve into the front buffer, 2 the color target with the most draws in the frame",
              Range{0, 2});
  REX_SETTING(std::string, spirv_dump, "",
              "Folder to write every SPIR-V shader module to, named by its hash, for "
              "tools/web/build_wgsl_cache.py",
              kInitOnly);
  REX_SETTING(std::string, wgsl_cache, "",
              "WGSL cache file (tools/web/build_wgsl_cache.py): shader modules whose SPIR-V hash is "
              "in it are created from its WGSL. Browsers take WGSL only",
              kInitOnly);
  REX_SETTING(bool, wgsl_only, false,
              "Create no shader module from SPIR-V: a module missing from gpu.webgpu.wgsl_cache "
              "fails, as in a browser",
              kInitOnly);
  REX_SETTING(bool, allow_present_mode_immediate, false,
              "Allow the immediate present mode (may tear) when gpu.vsync is off");
};

}  // namespace rex::gpu::webgpu
