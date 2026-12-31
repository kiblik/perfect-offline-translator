#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TINYASR_DIR="${1:-/home/wilder/.gemini/antigravity-cli/brain/6d667da6-d1c6-4566-8202-36bf21a70d0c/scratch/tinyasr-build/tinyasr}"
NDK_BIN="${ANDROID_NDK_BIN:-/home/wilder/Android/Sdk/ndk/27.0.12077973/toolchains/llvm/prebuilt/linux-x86_64/bin}"
JNI_SRC="$ROOT_DIR/android/app/src/main/cpp/tinyasr_jni.c"

if [[ ! -f "$TINYASR_DIR/Cargo.toml" ]]; then
  echo "TinyASR repo not found at $TINYASR_DIR" >&2
  exit 1
fi

cd "$TINYASR_DIR"

echo "==> Building TinyASR staticlib for Android arm64-v8a..."
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK_BIN/aarch64-linux-android26-clang" \
CC_aarch64_linux_android="$NDK_BIN/aarch64-linux-android26-clang" \
AR_aarch64_linux_android="$NDK_BIN/llvm-ar" \
cargo build --release --target aarch64-linux-android --features c-api

echo "==> Linking Android arm64-v8a libtinyasr_jni.so (16KB page aligned)..."
mkdir -p "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a"
"$NDK_BIN/aarch64-linux-android26-clang" \
  -O3 -fPIC -shared \
  -Wl,-z,max-page-size=16384 -Wl,--gc-sections \
  -I"$TINYASR_DIR/include" \
  "$JNI_SRC" \
  "$TINYASR_DIR/target/aarch64-linux-android/release/libtinyasr.a" \
  -llog -lz -lm -ldl \
  -o "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/libtinyasr_jni.so"
"$NDK_BIN/llvm-strip" --strip-unneeded "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/libtinyasr_jni.so"

echo "==> Building TinyASR staticlib for Android x86_64..."
CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER="$NDK_BIN/x86_64-linux-android26-clang" \
CC_x86_64_linux_android="$NDK_BIN/x86_64-linux-android26-clang" \
AR_x86_64_linux_android="$NDK_BIN/llvm-ar" \
cargo build --release --target x86_64-linux-android --features c-api

echo "==> Linking Android x86_64 libtinyasr_jni.so (16KB page aligned)..."
mkdir -p "$ROOT_DIR/android/app/src/main/jniLibs/x86_64"
"$NDK_BIN/x86_64-linux-android26-clang" \
  -O3 -fPIC -shared \
  -Wl,-z,max-page-size=16384 -Wl,--gc-sections \
  -I"$TINYASR_DIR/include" \
  "$JNI_SRC" \
  "$TINYASR_DIR/target/x86_64-linux-android/release/libtinyasr.a" \
  -llog -lz -lm -ldl \
  -o "$ROOT_DIR/android/app/src/main/jniLibs/x86_64/libtinyasr_jni.so"
"$NDK_BIN/llvm-strip" --strip-unneeded "$ROOT_DIR/android/app/src/main/jniLibs/x86_64/libtinyasr_jni.so"

echo "==> Building TinyASR shared lib for Linux x86_64 Desktop..."
cargo build --release --features c-api
mkdir -p "$ROOT_DIR/offlinetranslator/lib"
gcc -O3 -fPIC -shared \
  -Wl,--whole-archive "$TINYASR_DIR/target/release/libtinyasr.a" -Wl,--no-whole-archive \
  -lpthread -ldl -lm \
  -o "$ROOT_DIR/offlinetranslator/lib/libtinyasr-linux-x64.so"
strip --strip-unneeded "$ROOT_DIR/offlinetranslator/lib/libtinyasr-linux-x64.so"

ls -lh \
  "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/libtinyasr_jni.so" \
  "$ROOT_DIR/android/app/src/main/jniLibs/x86_64/libtinyasr_jni.so" \
  "$ROOT_DIR/offlinetranslator/lib/libtinyasr-linux-x64.so"
