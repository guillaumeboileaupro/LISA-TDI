#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Build Linux x86_64 wheels of LISA-TDI, its Rust extension and their pinned
# GW dependencies. Needs git, cargo, the interpreters, and in the current
# Python environment: pip, maturin==1.8.7 and ziglang==0.13.0.
#   bash scripts/build_packages.sh OUT python3.11 python3.12 ...
set -euo pipefail
out=$(realpath -m "$1"); shift
cd "$(dirname "$0")/.."
mkdir -p "$out"
if [ -n "$(ls -A "$out")" ]; then echo "$out is not empty" >&2; exit 1; fi
# glibc 2.28: RHEL 8, Debian 10, Ubuntu 20.04 and later. maturin checks it.
maturin build --release --zig --compatibility manylinux_2_28 \
    --manifest-path native/python/Cargo.toml --out "$out" --interpreter "$@"
python -m pip wheel --no-deps --wheel-dir "$out" .
grep -hE '^gw-(constants|core)' requirements-test.txt | sed 's/\[[a-z]*\]//' > "$out/pins.txt"
python -m pip wheel --no-deps --wheel-dir "$out" -r "$out/pins.txt"
rm "$out/pins.txt"
cd "$out"
sha256sum -- *.whl > SHA256SUMS
