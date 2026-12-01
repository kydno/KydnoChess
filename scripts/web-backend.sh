#!/bin/sh
# Builds and runs the KydnoChess Rust backend as a local HTTP/WebSocket server
# on http://127.0.0.1:${EN_CROISSANT_WEB_PORT:-1422} for the browser port.
set -e
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")/.."
[ -f aixchess.duckdb_extension ] || node scripts/prepare-aix-extension.mjs
cd src-tauri
cargo build --no-default-features
exec ./target/debug/kydnochess
