/**
 * @file        rex/filesystem/host_read_hook.h
 * @brief       A function called before each read of a host file
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <filesystem>

#include <rex/platform.h>
#include <rex/types.h>

namespace rex::filesystem {

/**
 * Called with the host path and the byte range before each read of a host file, on the reading
 * thread. It may block until the bytes are in the file: a browser build fetches game files from
 * its site as the title reads them.
 */
using HostReadHook = void (*)(const std::filesystem::path& path, u64 offset, u64 length);

/** Sets the hook, or clears it with nullptr. Set it before the title starts. */
REX_API void SetHostReadHook(HostReadHook hook);

/** Returns the hook, or nullptr. */
REX_API HostReadHook GetHostReadHook();

}  // namespace rex::filesystem
