# Dawn (Google's WebGPU implementation) for the WebGPU Xenos driver.
#
# The native build takes Google's prebuilt Dawn release, pinned to one tag. The same release also
# carries the emdawnwebgpu package for Emscripten, so the native and browser builds compile against
# the same webgpu.h. REXGLUE_DAWN_ROOT points at an unpacked release instead of downloading one.
#
# Defines rex-dawn, an imported static library with the Dawn and WebGPU headers. The shipped
# DawnConfig.cmake is not used: it misses find_dependency(Threads) and passes the MSVC-only
# -ignore:4221 link flag, which clang++ rejects.

set(REXGLUE_DAWN_TAG "v20261209.214942")
set(REXGLUE_DAWN_COMMIT "a7b7e01214203c12146cd6e136360edc20ef8bda")

if (WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
  set(_rexglue_dawn_package "Dawn-${REXGLUE_DAWN_COMMIT}-windows-latest-Release")
  set(_rexglue_dawn_sha256 "c8e3d9fb39a2486cbf70fea752bcf8dd3b33eca6368eb057d5e5ca0a0f96113d")
  set(_rexglue_dawn_library "lib/webgpu_dawn.lib")
else ()
  set(_rexglue_dawn_package "")
endif ()

# Emscripten: the release's emdawnwebgpu package, used as a local Emscripten port
# (--use-port=<package>/emdawnwebgpu.port.py), which implements webgpu.h on the browser's WebGPU.
if (EMSCRIPTEN)
  set(_rexglue_emdawnwebgpu_sha256 "b150acdd770b5376c4a552818518701c0713385119dc3fdd1b9a52669ac6ecec")
  set(dawn_dir "${CMAKE_BINARY_DIR}/_deps/dawn-${REXGLUE_DAWN_TAG}")
  set(port_file "${dawn_dir}/emdawnwebgpu_pkg/emdawnwebgpu.port.py")
  if (NOT EXISTS "${port_file}")
    set(archive "${dawn_dir}/emdawnwebgpu_pkg-${REXGLUE_DAWN_TAG}.zip")
    set(url "https://github.com/google/dawn/releases/download/${REXGLUE_DAWN_TAG}/"
            "emdawnwebgpu_pkg-${REXGLUE_DAWN_TAG}.zip"
    )
    string(JOIN "" url ${url})
    message(STATUS "Downloading emdawnwebgpu ${REXGLUE_DAWN_TAG}")
    file(
      DOWNLOAD "${url}" "${archive}"
      EXPECTED_HASH SHA256=${_rexglue_emdawnwebgpu_sha256}
      STATUS download_status
      TLS_VERIFY ON
    )
    list(GET download_status 0 download_code)
    if (NOT download_code EQUAL 0)
      file(REMOVE "${archive}")
      message(FATAL_ERROR "emdawnwebgpu download failed: ${download_status} (${url})")
    endif ()
    file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${dawn_dir}")
    file(REMOVE "${archive}")
  endif ()
  add_library(rex-dawn INTERFACE IMPORTED GLOBAL)
  target_compile_options(rex-dawn INTERFACE "--use-port=${port_file}")
  target_link_options(rex-dawn INTERFACE "--use-port=${port_file}")
  return()
endif ()

set(REXGLUE_DAWN_ROOT
    ""
    CACHE PATH "Unpacked Dawn release to use instead of downloading the pinned one"
)

function (_rexglue_dawn_fetch out_root)
  if (_rexglue_dawn_package STREQUAL "")
    message(FATAL_ERROR "REXGLUE_GPU_WEBGPU: no prebuilt Dawn for this platform; set "
                        "REXGLUE_DAWN_ROOT or turn REXGLUE_GPU_WEBGPU off"
    )
  endif ()
  set(dawn_dir "${CMAKE_BINARY_DIR}/_deps/dawn-${REXGLUE_DAWN_TAG}")
  set(root "${dawn_dir}/${_rexglue_dawn_package}")
  if (NOT EXISTS "${root}/${_rexglue_dawn_library}")
    set(archive "${dawn_dir}/${_rexglue_dawn_package}.tar.gz")
    set(url "https://github.com/google/dawn/releases/download/${REXGLUE_DAWN_TAG}/"
            "${_rexglue_dawn_package}.tar.gz"
    )
    string(JOIN "" url ${url})
    message(STATUS "Downloading Dawn ${REXGLUE_DAWN_TAG} (about 110 MB)")
    file(
      DOWNLOAD "${url}" "${archive}"
      EXPECTED_HASH SHA256=${_rexglue_dawn_sha256}
      STATUS download_status
      TLS_VERIFY ON
    )
    list(GET download_status 0 download_code)
    if (NOT download_code EQUAL 0)
      file(REMOVE "${archive}")
      message(FATAL_ERROR "Dawn download failed: ${download_status} (${url})")
    endif ()
    file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${dawn_dir}")
    file(REMOVE "${archive}")
  endif ()
  set(${out_root} "${root}" PARENT_SCOPE)
endfunction ()

if (REXGLUE_DAWN_ROOT)
  set(_rexglue_dawn_root "${REXGLUE_DAWN_ROOT}")
else ()
  _rexglue_dawn_fetch(_rexglue_dawn_root)
endif ()

if (NOT EXISTS "${_rexglue_dawn_root}/${_rexglue_dawn_library}")
  message(FATAL_ERROR "Dawn library not found: ${_rexglue_dawn_root}/${_rexglue_dawn_library}")
endif ()

find_package(Threads REQUIRED)
add_library(rex-dawn STATIC IMPORTED GLOBAL)
set_target_properties(
  rex-dawn PROPERTIES IMPORTED_LOCATION "${_rexglue_dawn_root}/${_rexglue_dawn_library}"
                      INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_rexglue_dawn_root}/include"
                      INTERFACE_INCLUDE_DIRECTORIES "${_rexglue_dawn_root}/include"
)
if (WIN32)
  set_property(
    TARGET rex-dawn PROPERTY INTERFACE_LINK_LIBRARIES user32 onecore_apiset dxguid Threads::Threads
  )
endif ()
message(STATUS "Dawn: ${_rexglue_dawn_root}")
