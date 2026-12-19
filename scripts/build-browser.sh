#!/usr/bin/env bash
# Build a browser-local engine, not a host CUDA container.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --release --target wasm32-unknown-unknown -p longlive-web --lib
wasm-bindgen --target web --no-typescript --out-dir web/pkg \
  target/wasm32-unknown-unknown/release/longlive_web.wasm
