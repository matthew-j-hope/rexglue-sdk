/**
 * @file        gpu/xenos/host/frame_capture.cpp
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/host/frame_capture.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>

#include <rex/platform.h>

namespace rex::gpu {

namespace {

std::string ReadEnvironment(const char* name) {
#if REX_PLATFORM_WIN32
  char* value = nullptr;
  size_t length = 0;
  if (_dupenv_s(&value, &length, name) == 0 && value) {
    std::string result(value);
    free(value);
    return result;
  }
  return {};
#else
  const char* value = std::getenv(name);
  return value ? std::string(value) : std::string();
#endif
}

u32 ReadEnvironmentU32(const char* name, u32 fallback) {
  const std::string value = ReadEnvironment(name);
  if (value.empty()) {
    return fallback;
  }
  const int parsed = std::atoi(value.c_str());
  return parsed > 0 ? static_cast<u32>(parsed) : 0;
}

}  // namespace

FrameCapture& FrameCapture::Get() {
  static FrameCapture capture;
  return capture;
}

FrameCapture::FrameCapture()
    : prefix_(ReadEnvironment("KP_CAPTURE")),
      every_(ReadEnvironmentU32("KP_CAPTURE_EVERY", 60)),
      max_(ReadEnvironmentU32("KP_CAPTURE_MAX", 8)),
      start_(ReadEnvironmentU32("KP_CAPTURE_START", 0)) {}

bool FrameCapture::BeginFrame() {
  const u32 frame = frame_++;
  if (prefix_.empty() || written_ >= max_ || every_ == 0 || frame < start_) {
    return false;
  }
  if ((frame - start_) % every_ != 0) {
    return false;
  }
  std::fprintf(stderr, "[capture] trigger frame %u\n", frame + 1);
  return true;
}

void FrameCapture::Write(const void* pixels, u32 width, u32 height, u32 row_pitch) {
  std::ofstream file(prefix_ + "_" + std::to_string(written_) + ".raw", std::ios::binary);
  const char* row = static_cast<const char*>(pixels);
  for (u32 y = 0; y < height; ++y) {
    file.write(row, static_cast<std::streamsize>(width) * 4);
    row += row_pitch;
  }
  std::fprintf(stderr, "[capture] wrote %u (%ux%u)\n", written_, width, height);
  ++written_;
}

}  // namespace rex::gpu
