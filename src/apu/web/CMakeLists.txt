# The browser's audio output (WebAssembly only): the mix goes into a ring in wasm memory, which an
# AudioWorklet on the page plays (see web_audio_driver.h).
add_library(rexapu-web ${REXGLUE_LIBRARY_TYPE} web_audio_driver.cpp)
add_library(rex::apu-web ALIAS rexapu-web)
rexglue_link_host_allocator(rexapu-web)
set_target_properties(
  rexapu-web
  PROPERTIES EXPORT_NAME apu-web
             CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(rexapu-web PRIVATE ${REXGLUE_ROOT}/src)
target_link_libraries(rexapu-web PRIVATE rexbase)
