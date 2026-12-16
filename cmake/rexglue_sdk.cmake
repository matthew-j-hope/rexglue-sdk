add_library(rexsdk INTERFACE)
target_link_libraries(
  rexsdk
  INTERFACE rexbase
            rexppc
            rexxenos
            rexkernel
            rexxam
            rexxbdm
            rexapp
)
set_target_properties(rexsdk PROPERTIES EXPORT_NAME sdk)
add_library(rex::sdk ALIAS rexsdk)

# WebAssembly: the module libraries are static and the host reaches them only through the static
# registration in each one's REX_DECLARE_MODULE, which the linker would drop from an archive, so
# the host links each one whole. The module names are the DLL names ModuleGroup::Load asks for.
if (REXGLUE_WEB)
  set(REXGLUE_WEB_MODULES
      rexfilesystem
      rexapu
      rexapu-web
      rexhid
      rexui
      rexgpu
      rexgpu-xenos-null
      rexxam
      rexxbdm
      rexkernel
  )
  if (REXGLUE_GPU_WEBGPU)
    list(APPEND REXGLUE_WEB_MODULES rexgpu-xenos-webgpu)
  endif ()
  foreach (_module IN LISTS REXGLUE_WEB_MODULES)
    target_compile_definitions(
      ${_module} PRIVATE REX_MODULE_NAME="${_module}"
    )
    target_link_libraries(rexsdk INTERFACE ${_module})
    # Whole archive: a module is a set of self-registering objects (module entry, XAM bodies,
    # exports) that nothing references, which a DLL keeps and a static link would drop. A plain
    # -u of a symbol in it loads the object, but wasm-ld still drops its unreferenced constructors.
    # $<LINK_LIBRARY:WHOLE_ARCHIVE> clashes with the normal link item, so the flags go here.
    target_link_options(
      rexsdk INTERFACE
      "SHELL:-Wl,--whole-archive $<TARGET_FILE:${_module}> -Wl,--no-whole-archive"
    )
  endforeach ()
endif ()
