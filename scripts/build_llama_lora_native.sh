#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
NDK_BIN="${ANDROID_NDK_BIN:-/home/wilder/Android/Sdk/ndk/28.2.13676358/toolchains/llvm/prebuilt/linux-x86_64/bin}"
if [[ ! -d "$NDK_BIN" ]]; then
  NDK_BIN="/home/wilder/Android/Sdk/ndk/27.0.12077973/toolchains/llvm/prebuilt/linux-x86_64/bin"
fi
CPP_DIR="$ROOT_DIR/android/app/src/main/cpp"
JNI_SRC="$CPP_DIR/llama_lora_jni.c"

# Locate libllama.so + libggml.so from merged_native_libs (provided by com.llamatik:core:2.6.0)
MERGED_LIBS="$ROOT_DIR/android/app/build/intermediates/merged_native_libs/release/mergeReleaseNativeLibs/out/lib"
if [[ ! -d "$MERGED_LIBS/arm64-v8a" ]]; then
  MERGED_LIBS="$ROOT_DIR/android/app/build/intermediates/merged_native_libs/debug/mergeDebugNativeLibs/out/lib"
fi
if [[ ! -f "$MERGED_LIBS/arm64-v8a/libllama.so" ]]; then
  echo "ERROR: libllama.so not found under $MERGED_LIBS — run gradle mergeReleaseNativeLibs first." >&2
  exit 1
fi

build_abi() {
  local abi="$1"
  local compiler="$2"
  local out_dir="$ROOT_DIR/android/app/src/main/jniLibs/$abi"
  local lib_dir="$MERGED_LIBS/$abi"
  mkdir -p "$out_dir"
  echo "==> Compiling Android $abi libllama_lora_jni.so (16KB page aligned)..."
  "$NDK_BIN/$compiler" \
    -O3 -fPIC -shared -Wall -Wextra -Werror \
    -Wl,-z,max-page-size=16384 -Wl,--gc-sections \
    -I"$CPP_DIR" \
    "$JNI_SRC" \
    -L"$lib_dir" -Wl,-rpath-link,"$lib_dir" \
    -lllama -lggml -llog -lm \
    -o "$out_dir/libllama_lora_jni.so"
  "$NDK_BIN/llvm-strip" --strip-unneeded "$out_dir/libllama_lora_jni.so"
}

build_abi "arm64-v8a" "aarch64-linux-android26-clang"
build_abi "x86_64" "x86_64-linux-android26-clang"

echo "==> Verifying dynamic deps & 16KB ELF alignment:"
ls -lh \
  "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/libllama_lora_jni.so" \
  "$ROOT_DIR/android/app/src/main/jniLibs/x86_64/libllama_lora_jni.so"
readelf -d "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/libllama_lora_jni.so" | grep NEEDED
readelf -l "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/libllama_lora_jni.so" | grep LOAD
