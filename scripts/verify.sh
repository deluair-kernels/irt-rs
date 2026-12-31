#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
(( ${#workflows[@]} == 0 )) || { echo "Hosted CI is disabled" >&2; exit 1; }
if git ls-files | grep -E '(^|/)(target/|__pycache__/|\.(status|prompt.txt|runner.sh|run.log|events.jsonl|last.md)$|.*\.(log|dta|DONE)$)'; then
    echo 'Tracked runner or build artifacts' >&2
    exit 1
fi
export CARGO_TARGET_DIR="$PWD/target"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RUSTFLAGS="-C target-cpu=native"
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo build --locked --release
cargo test --locked --release
cpu=-mcpu=native
if [[ $(uname -m) == x86_64 ]]; then cpu=-march=native; fi
clang -std=c11 -O3 "$cpu" -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
python_cmd=("${PYTHON:-/tmp/sota-venv/bin/python}")
if [[ ! -x "${python_cmd[0]}" ]]; then
    python_cmd=(uv run --no-project --python '>=3.11' --with numpy --with scipy python)
fi
if [[ ${1:-} == --benchmark ]]; then
    "${python_cmd[@]}" benchmarks/run.py
else
    "${python_cmd[@]}" benchmarks/check.py
fi
