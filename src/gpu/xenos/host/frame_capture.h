/**
 * @file        gpu/xenos/host/frame_capture.h
 * @brief       Raw frame capture of presented frames, shared by the presenters
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/types.h>

#include "gpu/xenos/xenos_export.h"

namespace rex::gpu {

/**
 * Writes presented frames as raw 4-byte-per-pixel files when KP_CAPTURE=<prefix> is set.
 *
 * KP_CAPTURE_START (default 0) is the first painted frame counted, KP_CAPTURE_EVERY (default 60)
 * the interval and KP_CAPTURE_MAX (default 8) the number of files. Files are
 * <prefix>_<n>.raw, rows packed with no padding, in the swapchain's byte order (BGRA).
 * Painting thread only.
 */
class REX_GPU_XENOS_API FrameCapture {
 public:
  /** Returns the capture configured from the environment. */
  static FrameCapture& Get();

  /** Counts a painted frame and returns true when it is captured. */
  bool BeginFrame();

  /**
   * Writes one captured frame.
   *
   * @param pixels The first row.
   * @param width Width in pixels.
   * @param height Height in pixels.
   * @param row_pitch Bytes from one row to the next.
   */
  void Write(const void* pixels, u32 width, u32 height, u32 row_pitch);

 private:
  FrameCapture();

  std::string prefix_;
  u32 every_ = 60;
  u32 max_ = 8;
  u32 start_ = 0;
  u32 frame_ = 0;
  u32 written_ = 0;
};

}  // namespace rex::gpu
