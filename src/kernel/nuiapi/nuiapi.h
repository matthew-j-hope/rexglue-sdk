/**
 * @file        kernel/nuiapi/nuiapi.h
 * @brief       The NuiApi system module, which serves the Kinect sensor API.
 */

#pragma once

#include <rex/platform.h>
#include <rex/types.h>
#include <rex/kernel/types/status.h>

namespace rex::kernel {
class TitleRuntime;
}

namespace rex::kernel::nuiapi {

/** Registers the NuiApi kernel module with the runtime. */
REX_KERNEL_API X_HANDLE CreateNuiApiModule(TitleRuntime& runtime);

}  // namespace rex::kernel::nuiapi
