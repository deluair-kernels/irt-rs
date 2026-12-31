#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
(( ${#workflows[@]} == 0 )) || { echo "Hosted CI is disabled" >&2; exit 1; }
export CARGO_TARGET_DIR="$PWD/target"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release
cargo test --release
clang -std=c11 -O3 -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
uv run --no-project --python ">=3.11" --with numpy --with scipy python benchmarks/check.py
