# Tint (Dawn's shader compiler) for the browser build: SPIR-V to WGSL at run time, for guest
# shaders missing from the shipped WGSL cache. Built on its own with Emscripten (see build.sh),
# then merged into one archive that the SDK links when REXGLUE_TINT_WEB_DIR is set.
cmake_minimum_required(VERSION 3.22)
project(rex_tint_web CXX C)

set(DAWN_SOURCE_DIR "" CACHE PATH "Dawn source at the commit of the pinned Dawn release")
if(NOT EXISTS "${DAWN_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "DAWN_SOURCE_DIR must point at a Dawn checkout")
endif()

foreach(off DAWN_ENABLE_D3D11 DAWN_ENABLE_D3D12 DAWN_ENABLE_METAL DAWN_ENABLE_NULL
            DAWN_ENABLE_WEBGPU_ON_WEBGPU DAWN_ENABLE_DESKTOP_GL DAWN_ENABLE_OPENGLES
            DAWN_ENABLE_VULKAN DAWN_USE_GLFW DAWN_USE_X11 DAWN_USE_WAYLAND DAWN_BUILD_SAMPLES
            DAWN_BUILD_TESTS DAWN_BUILD_BENCHMARKS DAWN_BUILD_PROTOBUF DAWN_ENABLE_SPIRV_VALIDATION
            TINT_BUILD_CMD_TOOLS TINT_BUILD_TESTS TINT_BUILD_BENCHMARKS TINT_BUILD_IR_BINARY
            TINT_BUILD_GLSL_WRITER TINT_BUILD_GLSL_VALIDATOR TINT_BUILD_HLSL_WRITER
            TINT_BUILD_MSL_WRITER TINT_BUILD_SPV_WRITER TINT_BUILD_NULL_WRITER
            TINT_ENABLE_IR_DUMPING TINT_ENABLE_IR_VALIDATION_ASSERTS)
  set(${off} OFF CACHE BOOL "" FORCE)
endforeach()
foreach(on TINT_BUILD_SPV_READER TINT_BUILD_WGSL_READER TINT_BUILD_WGSL_WRITER)
  set(${on} ON CACHE BOOL "" FORCE)
endforeach()

# Dawn adds SPIRV-Headers and SPIRV-Tools only outside Emscripten; Tint's SPIR-V reader needs them.
set(SPIRV_HEADERS_SKIP_EXAMPLES ON CACHE BOOL "" FORCE)
set(SPIRV_HEADERS_SKIP_INSTALL ON CACHE BOOL "" FORCE)
set(SPIRV_SKIP_TESTS ON CACHE BOOL "" FORCE)
set(SPIRV_SKIP_EXECUTABLES ON CACHE BOOL "" FORCE)
set(SKIP_SPIRV_TOOLS_INSTALL ON CACHE BOOL "" FORCE)
set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
add_subdirectory("${DAWN_SOURCE_DIR}/third_party/spirv-headers/src" spirv-headers)
add_subdirectory("${DAWN_SOURCE_DIR}/third_party/spirv-tools/src" spirv-tools EXCLUDE_FROM_ALL)

add_subdirectory("${DAWN_SOURCE_DIR}" dawn EXCLUDE_FROM_ALL)

add_library(rex_tint_web STATIC rex_tint_web.cc)
target_include_directories(rex_tint_web PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(rex_tint_web PRIVATE cxx_std_20)
target_link_libraries(rex_tint_web PRIVATE dawn_utils_config tint_lang_spirv_reader
                                           tint_lang_wgsl_writer)
target_include_directories(rex_tint_web PRIVATE "${DAWN_SOURCE_DIR}" "${DAWN_SOURCE_DIR}/include")
target_compile_definitions(rex_tint_web PRIVATE TINT_BUILD_SPV_READER=1 TINT_BUILD_WGSL_WRITER=1
                                                TINT_BUILD_WGSL_READER=1)
