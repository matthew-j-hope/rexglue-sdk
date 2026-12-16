#!/bin/sh
# Builds librex_tint_web.a (Tint's SPIR-V reader and WGSL writer plus SPIRV-Tools and abseil, one
# archive) for the browser build. Usage: build.sh <dawn source> <output folder>
# The Dawn source must be at the commit of the pinned Dawn release (cmake/rexglue_dawn.cmake), with
# third_party/spirv-tools/src, third_party/spirv-headers/src and third_party/abseil-cpp at the
# revisions in its DEPS. Needs EMSDK, cmake and ninja on PATH.
set -e
dawn=$(cd "$1" && pwd)
out=$2
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd -W 2>/dev/null || pwd)  # llvm-ar on Windows needs C:/ paths
build="$out/build"
"$EMSDK/upstream/emscripten/emcmake" cmake -G Ninja -S "$here" -B "$build" \
  -DDAWN_SOURCE_DIR="$dawn" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-pthread" -DCMAKE_CXX_FLAGS="-pthread -fwasm-exceptions"
ninja -C "$build" rex_tint_web
# One archive: every library the build produced (only rex_tint_web's dependencies were built).
mri="$build/merge.mri"
echo "CREATE $out/librex_tint_web.a" > "$mri"
find "$build" -name '*.a' | grep -v '/librex_tint_web.a$' | sort | while read -r lib; do echo "ADDLIB $lib" >> "$mri"; done
echo "ADDLIB $build/librex_tint_web.a" >> "$mri"
echo "SAVE" >> "$mri"
echo "END" >> "$mri"
"$EMSDK/upstream/bin/llvm-ar" -M < "$mri"
cp "$here/rex_tint_web.h" "$out/"
echo "$out/librex_tint_web.a: $(du -h "$out/librex_tint_web.a" | cut -f1)"
