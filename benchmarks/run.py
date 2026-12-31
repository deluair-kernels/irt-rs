"""Run from repository root after the native builds in scripts/verify.sh."""

import csv
import gzip
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.special import roots_hermitenorm

ROOT = Path("target")
DATA = Path("data")
RESULT = Path("benchmarks/results.json")
NAMES = [
    "HighBP",
    "HighChol",
    "Stroke",
    "HeartDiseaseorAttack",
    "DiffWalk",
    "Diabetes_binary",
]
RUNS = 9


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def prepare():
    source = DATA / "indicators.csv.gz"
    path = ROOT / "indicators.csv"
    path.write_bytes(gzip.decompress(source.read_bytes()))
    with path.open() as f:
        assert next(csv.reader(f)) == NAMES
    x = np.loadtxt(path, skiprows=1, delimiter=",", dtype=int)
    assert x.shape == (253680, 6) and np.isin(x, [0, 1]).all()
    t, w = roots_hermitenorm(48)
    np.savetxt(ROOT / "grid.txt", np.c_[t, np.log(w / w.sum())])
    return x


def measure(name, cmd):
    stata = ROOT / "stata.txt"
    if name == "Stata":
        stata.unlink(missing_ok=True)
    start = time.perf_counter()
    stdout = subprocess.check_output(cmd, text=True, timeout=150)
    wall = time.perf_counter() - start
    if name == "Stata":
        stdout = stata.read_text()
    vals = np.array([float(v) for v in stdout.split()])
    assert vals.shape == (20,) and np.isfinite(vals).all() and 0 < vals[0] <= wall
    return float(vals[0]), wall, vals[1:]


def table(result):
    rows = [
        "| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max Δ step | Max Δ SE | Max Δ EAP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, v in result["engines"].items():
        cells = [
            name,
            *(f"{v[key] * 1000:.4f}" for key in ("median_compute_s", "median_wall_s")),
            *(f"{v[key]:.2f}×" for key in ("compute_ratio", "wall_ratio")),
            *(f"{d:.3e}" for d in v["max_abs_vs_rust"]),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main():
    x = prepare()
    commands = {
        "Rust": ["target/release/kernel"],
        "Clang": ["target/reference"],
        "NumPy/SciPy": [sys.executable, "benchmarks/bench.py"],
        "R": [
            os.environ.get("RSCRIPT", "/opt/homebrew/bin/Rscript"),
            "--vanilla",
            "benchmarks/bench.R",
        ],
        "Stata": [
            os.environ.get(
                "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
            ),
            "-b",
            "do",
            "benchmarks/bench_stata.do",
        ],
    }
    runs = {k: [] for k in commands}
    for i in range(RUNS + 1):
        order = list(commands)
        for name in order[i % len(order) :] + order[: i % len(order)]:
            sample = measure(name, commands[name])
            if i:
                runs[name].append(sample)
        print("round", i, flush=True)
    log = Path("bench_stata.log").read_text().splitlines()
    version = next(
        line.split("StataNow")[-1].strip() for line in log if "StataNow" in line
    )
    assert any("SE" in line and "Standard Edition" in line for line in log)
    rust = runs["Rust"][0][2]
    data = {p.name: sha(p) for p in sorted(DATA.glob("*.csv*"))}
    result = {
        "utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string"),
        "cores": int(output("sysctl", "-n", "hw.ncpu")),
        "memory_bytes": int(output("sysctl", "-n", "hw.memsize")),
        "versions": {
            "rust": output("rustc", "-V"),
            "clang": output("clang", "--version").splitlines()[0],
            "R": output(*commands["R"][:2], "-e", "cat(R.version.string)"),
            "stata": "StataNow " + version + " SE",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "flags": {
            "rust": os.environ["RUSTFLAGS"],
            "clang": "-std=c11 -O3 -mcpu=native",
        },
        "sha256": data,
        "uncompressed_sha256": sha(ROOT / "indicators.csv"),
        "workload": "Complete unit-slope Rasch MML, observed covariance and person EAP",
        "columns": NAMES,
        "rows": len(x),
        "positives": x.sum(0).tolist(),
        "histogram": np.bincount(x.sum(1)).tolist(),
        "nodes": 48,
        "runs": RUNS,
        "warmups": 1,
        "parity_order": ["step", "SE", "EAP by total"],
        "steps": rust[:6].tolist(),
        "se": rust[6:12].tolist(),
        "eap": rust[12:].tolist(),
        "engines": {},
    }
    for name, records in runs.items():
        compute, wall, values = zip(*records)
        diff = np.abs(np.array(values) - rust).max(axis=0)
        assert diff.max() <= 1e-10, (name, diff)
        v = {
            "compute_s": compute,
            "wall_s": wall,
            "median_compute_s": statistics.median(compute),
            "median_wall_s": statistics.median(wall),
            "max_abs_vs_rust": [float(a.max()) for a in np.split(diff, [6, 12])],
            "first_run": values[0].tolist(),
        }
        result["engines"][name] = v
        for key in ["compute", "wall"]:
            metric = "median_" + key + "_s"
            v[key + "_ratio"] = v[metric] / result["engines"]["Rust"][metric]
    print(table(result))
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
