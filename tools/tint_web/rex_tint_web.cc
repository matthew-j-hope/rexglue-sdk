#include "rex_tint_web.h"

#include <vector>

#include "src/tint/lang/core/ir/module.h"
#include "src/tint/lang/spirv/reader/reader.h"
#include "src/tint/lang/wgsl/program/program.h"
#include "src/tint/lang/wgsl/writer/writer.h"

namespace rex::tint_web {

bool SpirvToWgsl(const uint32_t* words, size_t word_count, std::string& wgsl, std::string& error) {
  std::vector<uint32_t> data(words, words + word_count);
  tint::spirv::reader::Options reader_options;
  auto ir = tint::spirv::reader::ReadIR(data, reader_options);
  if (ir != tint::Success) {
    error = "SPIR-V: " + ir.Failure().reason;
    return false;
  }
  tint::wgsl::writer::Options writer_options;
  writer_options.allow_non_uniform_derivatives = true;
  writer_options.disable_unreachable_code_warning = true;
  writer_options.allowed_features = tint::wgsl::AllowedFeatures::Everything();
  auto program = tint::wgsl::writer::ProgramFromIR(ir.Get(), writer_options);
  if (program != tint::Success) {
    error = "IR to program: " + program.Failure().reason;
    return false;
  }
  auto result = tint::wgsl::writer::Generate(program.Get(), writer_options);
  if (result != tint::Success) {
    error = "WGSL: " + result.Failure().reason;
    return false;
  }
  wgsl = std::move(result->wgsl);
  return true;
}

}  // namespace rex::tint_web
