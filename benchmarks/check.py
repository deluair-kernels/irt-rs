"""Independent LSAT calibration, scoring and timed scalar EAP checks."""

import json
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq, minimize
from scipy.special import expit, roots_hermitenorm

# ltm Section VI, Item 1 is the most significant bit.
counts = [
    3,
    6,
    2,
    11,
    1,
    1,
    3,
    4,
    1,
    8,
    0,
    16,
    0,
    3,
    2,
    15,
    10,
    29,
    14,
    81,
    3,
    28,
    15,
    80,
    16,
    56,
    21,
    173,
    11,
    61,
    28,
    298,
]
patterns = (np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1
x = np.repeat(patterns, counts, axis=0)
np.testing.assert_array_equal(x.sum(0), [924, 709, 553, 763, 870])
q, repeats = 64, 1000
theta, w = roots_hermitenorm(q)
w /= w.sum()


def run(*args, data=None):
    return subprocess.run(
        args, input=data, capture_output=True, text=True, check=True
    ).stdout.strip()


def objective(b):
    p = expit(theta - b[:, None])
    mass = np.exp(patterns @ np.log(p) + (1 - patterns) @ np.log1p(-p)) * w
    z = mass.sum(1)
    grad = patterns - (mass / z[:, None]) @ p.T
    return -np.dot(counts, np.log(z)), np.array(counts) @ grad


with tempfile.TemporaryDirectory() as tmp:
    bank, rows = Path(tmp) / "bank", Path(tmp) / "rows"
    bank.write_text("rasch 1 0 0\n" * 5)
    np.savetxt(rows, x, fmt="%d", delimiter=",")
    fit = run("target/release/irt", "em", bank, rows, str(q))
    b = np.array([float(line.split()[2]) for line in fit.splitlines()])
    ref = minimize(objective, np.zeros(5), jac=True, method="BFGS", tol=1e-8)
    np.testing.assert_allclose(b, ref.x, atol=3e-5, rtol=0)
    bank.write_text(fit)
    p = expit(theta - b[:, None])
    mass = w * np.prod(np.where(x[:, :, None], p, 1 - p), axis=1)
    eap = (mass @ theta) / mass.sum(1)

    def cli(op):
        return np.fromstring(
            run("target/release/irt", op, bank, rows, str(q)), sep="\n"
        )

    np.testing.assert_allclose(cli("eap"), eap, atol=1e-12, rtol=0)
    for op in ["map", "wle", "mle"]:

        def root(s, op=op):
            def eq(t):
                prob = expit(t - b)
                info = prob * (1 - prob)
                adj = (
                    np.dot(info, 1 - 2 * prob) / (2 * info.sum()) if op == "wle" else 0
                )
                return s - prob.sum() + adj - (t if op == "map" else 0)

            return brentq(eq, -15, 15)

        mask = np.isin(x.sum(1), range(1, 5)) if op == "mle" else np.ones(len(x), bool)
        np.savetxt(rows, x[mask], fmt="%d", delimiter=",")
        roots = {s: root(s) for s in np.unique(x[mask].sum(1))}
        np.testing.assert_allclose(
            cli(op), [roots[v] for v in x[mask].sum(1)], atol=2e-8, rtol=0
        )

    np.savetxt(rows, x, fmt="%d", delimiter=",")
    sx = np.array(
        [
            list(map(float, line.split(",")))
            for line in run(
                "target/release/irt", "sx2", bank, rows, str(q)
            ).splitlines()
        ]
    )
    # Enumerate patterns directly instead of convolving rest-score distributions.
    model_mass = np.exp(patterns @ np.log(p) + (1 - patterns) @ np.log1p(-p)) @ w
    for i in range(5):
        stat = 0.0
        kept = 0
        for s in range(1, 5):
            group = patterns.sum(1) == s
            freq = np.bincount(patterns[group, i], weights=np.array(counts)[group])
            pred = np.bincount(patterns[group, i], weights=model_mass[group])
            pred *= freq.sum() / pred.sum()
            if pred.min() >= 1:
                stat += ((freq - pred) ** 2 / pred).sum()
                kept += 1
        np.testing.assert_allclose(
            sx[i], [stat, kept - 1, kept, 4 - kept], atol=1e-10, rtol=0
        )
    bank.write_text("rasch 1 0 0\n" * 5)
    mh_fit = run("target/release/irt", "mhrm", bank, rows, "0", "250")
    stochastic = np.array([float(line.split()[2]) for line in mh_fit.splitlines()])
    np.testing.assert_allclose(stochastic, b, atol=0.08, rtol=0)
    # Item-based contrast tests computation only, not a demographic DIF claim.
    y, group, z = x[:, 4], x[:, 0], x[:, 1:4].sum(1)
    np.savetxt(rows, np.column_stack((y, group, z)), fmt="%d", delimiter=",")
    design = np.column_stack((np.ones(len(y)), z, group, z * group))
    dev = []
    for n in range(2, 5):

        def loss(beta, n=n):
            eta = design[:, :n] @ beta
            return np.logaddexp(0, eta).sum() - y @ eta

        dev.append(2 * minimize(loss, np.zeros(n), method="BFGS").fun)
    lr = np.fromstring(run("target/release/irt", "dif", "logistic", rows), sep=",")
    np.testing.assert_allclose(
        lr, [dev[0] - dev[1], dev[1] - dev[2], dev[0] - dev[2]], atol=1e-7, rtol=0
    )
    observed = np.fromstring(run("target/release/irt", "dif", "mh", rows), sep=",")
    from scipy.stats import hypergeom

    num = den = delta = var = 0.0
    for s in np.unique(z):
        a, c, d, e = np.bincount((2 * group + y)[z == s], minlength=4)
        size = a + c + d + e
        num += a * e / size
        den += c * d / size
        rv = hypergeom(size, c + e, d + e)
        delta += e - rv.mean()
        var += rv.var()
    np.testing.assert_allclose(
        observed, [num / den, max(0, abs(delta) - 0.5) ** 2 / var], atol=1e-11, rtol=0
    )

    # Recode pairs as ordered sums for a numerical two-factor check only.
    mixed = np.column_stack((x[:, :2].sum(1), x[:, 2:4].sum(1), x[:, 4]))
    np.savetxt(rows, mixed, fmt="%d", delimiter=",")
    spec = "grm 1,0 -1,1 0\ngpcm 0,1 -1,1 0\n3pl 1,1 0 0.1\n"
    bank.write_text(spec)
    nodes, weights = roots_hermitenorm(11)
    u, v = np.array(np.meshgrid(nodes, nodes)).reshape(2, -1)
    prior = np.outer(weights, weights).ravel() / (2 * np.pi)

    def multi(spec):
        prob = prior.copy()[None, :]
        for item, line in enumerate(spec.splitlines()):
            model, loads, steps, c = line.split()
            a = np.fromstring(loads, sep=",")
            z = a[0] * u + a[1] * v
            step = np.fromstring(steps, sep=",")
            if model == "grm":
                p1, p2 = expit(z - step[:, None])
                curve = np.stack([1 - p1, p1 - p2, p2])
            elif model == "gpcm":
                curve = np.exp(
                    np.stack([np.zeros_like(z), z - step[0], 2 * z - step.sum()])
                )
                curve /= curve.sum(axis=0)
            else:
                correct = float(c) + (1 - float(c)) * expit(z - step[0])
                curve = np.stack([1 - correct, correct])
            prob = prob * curve[mixed[:, item]]
        return np.log(prob.sum(1)).sum(), prob @ np.stack([u, v]).T / prob.sum(1)[
            :, None
        ]

    initial, expected_scores = multi(spec)
    from io import StringIO

    got = np.loadtxt(
        StringIO(run("target/release/irt", "eap", bank, rows, "11")), delimiter=","
    )
    np.testing.assert_allclose(got, expected_scores, atol=1e-12, rtol=0)
    for op, iterations in [("em", "5"), ("mhrm", "30")]:
        calibrated = run("target/release/irt", op, bank, rows, "11", iterations)
        assert multi(calibrated)[0] > initial
        assert calibrated.splitlines()[0].split()[1].endswith(",0")
        assert calibrated.splitlines()[1].split()[1].startswith("0,")
    bank.write_text("2pl 1,0 0 0\n2pl 0,1 0 0\n2pl 1,1 0 0\n")
    slopes = np.array([[1, 0], [0, 1], [1, 1]])
    probs = expit(slopes @ [0.3, -0.2])
    info = np.fromstring(run("target/release/irt", "info", bank, "0.3,-0.2"), sep=",")
    np.testing.assert_allclose(
        info.reshape(2, 2),
        slopes.T @ np.diag(probs * (1 - probs)) @ slopes,
        atol=1e-14,
        rtol=0,
    )

payload = (
    f"1000 5 {q} {repeats}\n"
    + " ".join(map(str, b))
    + "\n"
    + " ".join(map(str, x.ravel()))
)
grid = "\n" + "\n".join(f"{t} {v}" for t, v in zip(theta, w))


def timed(path, data):
    return [
        list(map(float, line.split())) for line in run(path, data=data).splitlines()
    ][1:]


runs = {
    "rust": timed("target/release/kernel", payload),
    "clang": timed("target/reference", payload + grid),
}
table = np.prod(np.where(patterns[:, :, None], p, expit(b[:, None] - theta)), axis=1)
table *= w
bits = 1 << np.arange(4, -1, -1)
work = np.empty((len(x), q))


def kernel():
    for _ in range(repeats):
        index = x @ bits
        np.take(table, index, axis=0, out=work, mode="clip")
        scores = (work @ theta) / work.sum(axis=1)
    return scores


kernel()
runs["numpy"] = []
for _ in range(9):
    start = time.perf_counter()
    scores = kernel()
    elapsed = time.perf_counter() - start
    runs["numpy"].append(
        [elapsed, float(scores @ scores), int(np.rint(scores**2 * 1e9).sum())]
    )
expected = float(eap @ eap)
fixed = int(np.rint(eap**2 * 1e9).sum())
for values in runs.values():
    assert len(values) == 9
    np.testing.assert_allclose([v for _, v, _ in values], expected, atol=1e-10, rtol=0)
    assert all(v == fixed for _, _, v in values)
med = {k: statistics.median(t for t, _, _ in values) for k, values in runs.items()}
result = {
    "utc": datetime.now(UTC).isoformat(),
    "platform": platform.platform(),
    "cpu": run("sysctl", "-n", "machdep.cpu.brand_string")
    if platform.system() == "Darwin"
    else platform.processor() or platform.machine(),
    "rust": run("rustc", "-V"),
    "clang": run("clang", "--version").splitlines()[0],
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "rows": len(x),
    "items": 5,
    "nodes": q,
    "repeats": repeats,
    "warmups": 1,
    "runs": 9,
    "steps": b.tolist(),
    "checksum_sum_rounded_squared_eap_x1e9": fixed,
    "raw_checksums": {k: v[0][1] for k, v in runs.items()},
    "seconds": {k: [t for t, _, _ in v] for k, v in runs.items()},
    "median_seconds": med,
    "speedup": {k: v / med["rust"] for k, v in med.items()},
}
Path("benchmarks/results.json").write_text(json.dumps(result, indent=2) + "\n")
print(med, result["speedup"], result["raw_checksums"])
