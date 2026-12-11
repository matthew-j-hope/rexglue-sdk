/**
 * @file        gpu/xenos/webgpu/webgpu_spirv_util.cpp
 * @brief       Changes to prebuilt SPIR-V so WebGPU accepts it
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "gpu/xenos/webgpu/webgpu_spirv_util.h"

#include "gpu/xenos/host/webgpu/webgpu_provider.h"

#include <unordered_map>

namespace rex::gpu::webgpu {

namespace {
constexpr u32 kOpName = 5;
constexpr u32 kOpDecorate = 71;
constexpr u32 kOpMemberDecorate = 72;
constexpr u32 kOpDecorationGroup = 73;
constexpr u32 kOpGroupDecorate = 74;
constexpr u32 kOpGroupMemberDecorate = 75;
constexpr u32 kOpDecorateId = 332;
constexpr u32 kOpDecorateString = 5632;
constexpr u32 kOpMemberDecorateString = 5633;
constexpr u32 kOpTypePointer = 32;
constexpr u32 kOpVariable = 59;
constexpr u32 kStorageClassUniform = 2;
constexpr u32 kStorageClassPushConstant = 9;
constexpr u32 kDecorationBinding = 33;
constexpr u32 kDecorationDescriptorSet = 34;

bool IsAnnotation(u32 opcode) {
  switch (opcode) {
    case kOpDecorate:
    case kOpMemberDecorate:
    case kOpDecorationGroup:
    case kOpGroupDecorate:
    case kOpGroupMemberDecorate:
    case kOpDecorateId:
    case kOpDecorateString:
    case kOpMemberDecorateString:
      return true;
    default:
      return false;
  }
}

// Opcodes with the result type as the first operand that can produce a pointer.
bool HasPointerResultType(u32 opcode) {
  switch (opcode) {
    case kOpVariable:
    case 65:  // OpAccessChain
    case 66:  // OpInBoundsAccessChain
    case 67:  // OpPtrAccessChain
    case 70:  // OpInBoundsPtrAccessChain
    case 83:  // OpCopyObject
    case 55:  // OpFunctionParameter
      return true;
    default:
      return false;
  }
}
}  // namespace

bool SPIRVPushConstantsToUniformBuffer(std::vector<u32>& spirv, u32 set, u32 binding) {
  if (spirv.size() < 5) {
    return false;
  }
  struct Instruction {
    size_t offset;
    u32 opcode;
    u32 word_count;
  };
  std::vector<Instruction> instructions;
  for (size_t i = 5; i < spirv.size();) {
    const u32 word_count = spirv[i] >> 16;
    if (!word_count || i + word_count > spirv.size()) {
      return false;
    }
    instructions.push_back({i, spirv[i] & 0xFFFF, word_count});
    i += word_count;
  }

  // Uniform pointer types that exist already, by pointee, to avoid duplicate pointer types.
  std::unordered_map<u32, u32> uniform_pointers;
  for (const Instruction& instruction : instructions) {
    if (instruction.opcode == kOpTypePointer && instruction.word_count == 4 &&
        spirv[instruction.offset + 2] == kStorageClassUniform) {
      uniform_pointers.emplace(spirv[instruction.offset + 3], spirv[instruction.offset + 1]);
    }
  }
  std::unordered_map<u32, u32> remap;
  std::vector<bool> removed(instructions.size(), false);
  std::vector<u32> variables;
  for (size_t i = 0; i < instructions.size(); ++i) {
    const Instruction& instruction = instructions[i];
    if (instruction.opcode == kOpTypePointer && instruction.word_count == 4 &&
        spirv[instruction.offset + 2] == kStorageClassPushConstant) {
      const u32 id = spirv[instruction.offset + 1];
      const u32 pointee = spirv[instruction.offset + 3];
      auto existing = uniform_pointers.find(pointee);
      if (existing != uniform_pointers.end()) {
        remap.emplace(id, existing->second);
        removed[i] = true;
      } else {
        spirv[instruction.offset + 2] = kStorageClassUniform;
        uniform_pointers.emplace(pointee, id);
      }
    } else if (instruction.opcode == kOpVariable && instruction.word_count >= 4 &&
               spirv[instruction.offset + 3] == kStorageClassPushConstant) {
      spirv[instruction.offset + 3] = kStorageClassUniform;
      variables.push_back(spirv[instruction.offset + 2]);
    }
  }
  if (variables.empty()) {
    return true;
  }
  for (size_t i = 0; i < instructions.size(); ++i) {
    const Instruction& instruction = instructions[i];
    if (removed[i]) {
      continue;
    }
    if (instruction.opcode == kOpName && remap.count(spirv[instruction.offset + 1])) {
      removed[i] = true;
      continue;
    }
    if (HasPointerResultType(instruction.opcode) && instruction.word_count >= 2) {
      auto it = remap.find(spirv[instruction.offset + 1]);
      if (it != remap.end()) {
        spirv[instruction.offset + 1] = it->second;
      }
    }
  }

  // Rebuild, with the set and binding decorations after the last annotation.
  size_t last_annotation = 0;
  for (size_t i = 0; i < instructions.size(); ++i) {
    if (IsAnnotation(instructions[i].opcode)) {
      last_annotation = i + 1;
    }
  }
  std::vector<u32> result(spirv.begin(), spirv.begin() + 5);
  result.reserve(spirv.size() + variables.size() * 8);
  for (size_t i = 0; i <= instructions.size(); ++i) {
    if (i == last_annotation) {
      for (u32 variable : variables) {
        result.insert(result.end(), {(4u << 16) | kOpDecorate, variable,
                                     kDecorationDescriptorSet, set});
        result.insert(result.end(),
                      {(4u << 16) | kOpDecorate, variable, kDecorationBinding, binding});
      }
    }
    if (i == instructions.size()) {
      break;
    }
    if (!removed[i]) {
      result.insert(result.end(), spirv.begin() + instructions[i].offset,
                    spirv.begin() + instructions[i].offset + instructions[i].word_count);
    }
  }
  spirv.swap(result);
  return true;
}

wgpu::ComputePipeline CreatePrebuiltComputePipeline(const WebGPUProvider& provider,
                                                    const u32* code, size_t size_bytes,
                                                    u32 constants_group, const char* label,
                                                    std::string& error_out) {
  error_out.clear();
  std::vector<u32> spirv(code, code + size_bytes / sizeof(u32));
  if (!SPIRVPushConstantsToUniformBuffer(spirv, constants_group, 0)) {
    error_out = "malformed SPIR-V";
    return nullptr;
  }
  const wgpu::Device& device = provider.GetDevice();
  wgpu::ShaderSourceSPIRV source{};
  source.codeSize = static_cast<u32>(spirv.size());
  source.code = spirv.data();
  wgpu::ShaderModuleDescriptor module_descriptor{};
  module_descriptor.nextInChain = &source;
  module_descriptor.label = label;
  device.PushErrorScope(wgpu::ErrorFilter::Validation);
  wgpu::ComputePipelineDescriptor descriptor{};
  descriptor.label = label;
  descriptor.compute.module = device.CreateShaderModule(&module_descriptor);
  descriptor.compute.entryPoint = "main";
  wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&descriptor);
  provider.GetInstance().WaitAny(
      device.PopErrorScope(wgpu::CallbackMode::WaitAnyOnly,
                           [&error_out](wgpu::PopErrorScopeStatus, wgpu::ErrorType type,
                                        wgpu::StringView message) {
                             if (type != wgpu::ErrorType::NoError) {
                               error_out.assign(message.data, message.length);
                             }
                           }),
      UINT64_MAX);
  return error_out.empty() ? pipeline : nullptr;
}

}  // namespace rex::gpu::webgpu
