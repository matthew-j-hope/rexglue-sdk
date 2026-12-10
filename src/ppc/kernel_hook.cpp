#include <atomic>
#include <cstdio>

#include <rex/assert.h>
#include <rex/platform.h>
#include <rex/logging/log_category.h>
#include <rex/ppc/context.h>
#include <rex/ppc/hook.h>
#include <rex/ppc/kernel_hook.h>
#include <rex/ppc/recompiled_code.h>

#include "ppc/kernel_hook.h"

namespace rex::ppc {

namespace {

std::atomic<const KernelHooks*> g_hooks{nullptr};

const KernelHooks* GetHooks() {
  return g_hooks.load(std::memory_order_acquire);
}

/** Logs the guest registers, and the words at the addresses they hold, before the trap stops. */
void LogTrapState(PPCContext& ctx, u8* base) {
  std::fprintf(stderr, "[trap] target %08X lr %08X\n", ctx.last_indirect_target,
               static_cast<u32>(ctx.lr));
  const PPCRegister* gprs[32] = {
      &ctx.r0,  &ctx.r1,  &ctx.r2,  &ctx.r3,  &ctx.r4,  &ctx.r5,  &ctx.r6,  &ctx.r7,
      &ctx.r8,  &ctx.r9,  &ctx.r10, &ctx.r11, &ctx.r12, &ctx.r13, &ctx.r14, &ctx.r15,
      &ctx.r16, &ctx.r17, &ctx.r18, &ctx.r19, &ctx.r20, &ctx.r21, &ctx.r22, &ctx.r23,
      &ctx.r24, &ctx.r25, &ctx.r26, &ctx.r27, &ctx.r28, &ctx.r29, &ctx.r30, &ctx.r31};
  for (int i = 0; i < 32; ++i) {
    const u32 value = gprs[i]->u32;
    std::fprintf(stderr, "[trap] r%-2d %08X", i, value);
    // Guest heaps and the XEX image: show the first words there. Stacks (0x70000000) as well.
    if ((base || REX_PLATFORM_EMSCRIPTEN) && value >= 0x40000000u && value < 0xA0000000u && (value & 3) == 0) {
      const auto* words = reinterpret_cast<const u8*>(base) + value;
      for (int w = 0; w < 6; ++w) {
        const u8* b = words + w * 4;
        std::fprintf(stderr, " %02X%02X%02X%02X", b[0], b[1], b[2], b[3]);
      }
    }
    std::fprintf(stderr, "\n");
  }
  std::fflush(stderr);
}

void InvalidFunctionTrap(PPCContext& ctx, u8* base) {
  LogTrapState(ctx, base);
  REXCPU_FATAL("Call to invalid or unregistered function at guest address 0x{:08X}",
               ctx.last_indirect_target);
}

}  // namespace

void SetKernelHooks(const KernelHooks* hooks) {
  g_hooks.store(hooks, std::memory_order_release);
}

BoundThread GetBoundThread() {
  const KernelHooks* hooks = GetHooks();
  if (hooks == nullptr || hooks->get_bound_thread == nullptr) {
    return {nullptr, nullptr};
  }
  return hooks->get_bound_thread();
}

PPCFunc* ResolveFunction(u32 guest_address) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->resolve_function != nullptr) {
    if (PPCFunc* func = hooks->resolve_function(guest_address)) {
      return func;
    }
  }
  return &InvalidFunctionTrap;
}

#ifndef NDEBUG
void detail::CheckHookContext(const PPCContext& ctx, const char* name) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->check_hook_context != nullptr) {
    hooks->check_hook_context(ctx, name);
  }
}
#endif

void detail::CheckBoundDetourLocalWrites(const char* name, const PPCContext& at_entry,
                                         const PPCContext& at_exit, std::atomic_flag& warned) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->check_bound_detour_local_writes != nullptr) {
    hooks->check_bound_detour_local_writes(name, at_entry, at_exit, warned);
  }
}

void detail::CheckBoundDetourArguments(const char* name, PPCFunc* host, u8 declared_gpr,
                                       u16 declared_fpr) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->check_bound_detour_arguments != nullptr) {
    hooks->check_bound_detour_arguments(name, host, declared_gpr, declared_fpr);
  }
}

void detail::WriteDebugText(u32 address, u32 length) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->write_debug_text != nullptr) {
    hooks->write_debug_text(address, length);
  }
}

}  // namespace rex::ppc
