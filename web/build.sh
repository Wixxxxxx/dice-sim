#!/bin/sh
# Build the browser version into web/dist, ready for any static file host.
#
# Needs, once:
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version <the wasm-bindgen in Cargo.lock>
set -eu
cd "$(dirname "$0")/.."

cargo build --profile web --target wasm32-unknown-unknown
rm -rf web/dist
mkdir -p web/dist
wasm-bindgen --target web --no-typescript --remove-name-section --out-dir web/dist \
    target/wasm32-unknown-unknown/web/dice-sim.wasm
cp web/index.html web/worker.js web/dist/

if [ "${1:-}" = serve ]; then
    port="${2:-8080}"
    echo "Open http://localhost:$port"
    exec python3 -m http.server "$port" --bind 127.0.0.1 --directory web/dist
fi
