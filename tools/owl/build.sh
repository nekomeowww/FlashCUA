#!/usr/bin/env bash
# Use an isolated archive so the source checkout stays untouched.
set -euo pipefail
src=${1:?pass a path to an AUV clone with e7b6af19}
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git -C "$src" archive e7b6af196a098726564fa0127e2cc3d115146642 | tar -xf - -C "$work"
(
    cd "$work"
    git apply --unidiff-zero "$here/button-delay.patch"
    mkdir -p crates/auv-driver-linux-x11/examples
    cp "$here/direct.rs" crates/auv-driver-linux-x11/examples/direct.rs
    cargo build --locked --release -p auv-driver-linux-x11 --example direct --target-dir target
)
install -m755 "$work/target/release/examples/direct" ./direct
