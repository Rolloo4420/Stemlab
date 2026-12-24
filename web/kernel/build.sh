#!/bin/sh
# Rebuilds the committed .wasm files (needs clang and wasm-ld).
cd "$(dirname "$0")"
for v in simd relaxed; do
  for s in "" -shared; do
    extra="-msimd128"; [ $v = relaxed ] && extra="-msimd128 -mrelaxed-simd"
    shared=""; [ -n "$s" ] && shared="-Wl,--shared-memory"
    clang --target=wasm32 -O3 -nostdlib -fno-builtin -matomics -mbulk-memory $extra -Wl,--no-entry -Wl,--import-memory \
      -Wl,--export=__stack_pointer -Wl,--export=__heap_base -Wl,--initial-memory=134217728 -Wl,--max-memory=1073741824 \
      -Wl,-z,stack-size=65536 $shared -o lstm-$v$s.wasm lstm.c
  done
done
