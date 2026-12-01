#!/bin/sh
# Runs the browser port: Rust backend (:1422) + Vite frontend (:1420).
cd "$(dirname "$0")/.."
sh scripts/web-backend.sh &
BACKEND=$!
trap 'kill $BACKEND 2>/dev/null' EXIT INT TERM
pnpm exec vite
