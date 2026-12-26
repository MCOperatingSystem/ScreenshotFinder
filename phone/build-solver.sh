#!/usr/bin/env bash
# Builds the coordinate solver (core/) for phones into phone/libs, before the phone kit packs the app.
# (Android only starts programs that are called lib*.so and come with the app.)
set -euo pipefail
cd "$(dirname "$0")/../core"
bin=${ANDROID_NDK_LATEST_HOME:-$ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin
rustup target add aarch64-linux-android x86_64-linux-android
for pair in aarch64:arm64-v8a x86_64:x86_64; do
  arch=${pair%%:*} abi=${pair#*:} name=${pair%%:*}-linux-android
  linker=CARGO_TARGET_$(tr a-z- A-Z_ <<<"$name")_LINKER
  # (phones with 16 KB memory pages)
  env "$linker=$bin/${name}29-clang" "CC_${name//-/_}=$bin/${name}29-clang" RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384 -C strip=symbols" \
    cargo build --release --target "$name" --bin screenshotfinder-solve
  mkdir -p "../phone/libs/$abi"
  cp "target/$name/release/screenshotfinder-solve" "../phone/libs/$abi/libscreenshotfinder-solve.so"
done
ls -l ../phone/libs/*
