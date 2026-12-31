"""Independent LSAT calibration, scoring and empirical parity checks."""

import json
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from run import NAMES, RESULT, measure, prepare, sha, table
from scipy.optimize import brentq, minimize
from scipy.special import expit, roots_hermitenorm

# ltm Section VI, Item 1 is the most significant bit.
x = np.loadtxt("data/lsat.csv", delimiter=",", skiprows=1, dtype=int)
counts = np.bincount(x @ (1 << np.arange(4, -1, -1)), minlength=32)
patterns = (np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1
assert x.shape == (1000, 5)
np.testing.assert_array_equal(x.sum(0), [924, 709, 553, 763, 870])
q = 64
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

    # Validate robust DIF covariance in observation space, including the
    # cluster hat matrix (the library uses a four-dimensional identity).
    def inference(*args):
        return json.loads(run("target/release/irt", "dif", "logistic", rows, *args))

    model = inference("model")
    prob = expit(design @ model["coefficients"])
    score = design * (y - prob)[:, None]
    np.testing.assert_allclose(score.sum(0), 0, atol=1e-7)
    rootw = np.sqrt(prob * (1 - prob))
    a = design * rootw[:, None]
    bread = np.linalg.inv(a.T @ a)
    leverage = (a @ bread * a).sum(1)

    def compare(method, cov, *args):
        got = inference(method, *args)
        np.testing.assert_allclose(got["covariance"], cov.ravel(), atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            got["se"], np.sqrt(cov.diagonal()), atol=1e-10, rtol=0
        )

    compare("model", bread)
    for j, scale in enumerate(
        [
            np.ones(len(y)),
            np.full(len(y), len(y) / (len(y) - 4)),
            1 / (1 - leverage),
            1 / (1 - leverage) ** 2,
        ]
    ):
        compare(f"hc{j}", bread @ score.T @ (score * scale[:, None]) @ bread)
    lag = score.T @ score
    for l in [1, 2]:
        temp = score[l:].T @ score[:-l]
        lag += (1 - l / 3) * (temp + temp.T)
    compare("hac", bread @ lag @ bread, "2")
    boot = inference("bootstrap", "30")
    assert np.all(np.array(boot["se"]) > 0) and boot == inference("bootstrap", "30")
    # Row blocks exercise cluster algebra only.
    ids = np.arange(len(y)) // 20
    np.savetxt(rows, np.c_[y, group, z, ids], fmt="%d", delimiter=",")
    g = len(np.unique(ids))
    for j, scale in enumerate(
        [g / (g - 1) * (len(y) - 1) / (len(y) - 4), 1, (g - 1) / g], 1
    ):
        sums = []
        for h in np.unique(ids):
            sel = ids == h
            block = a[sel]
            ev, u = np.linalg.eigh(np.eye(len(block)) - block @ bread @ block.T)
            adj = (u * ev ** (-(j - 1) / 2)) @ u.T
            sums.append(block.T @ adj @ ((y - prob) / rootw)[sel])
        sums = np.array(sums)
        compare(f"crv{j}", scale * bread @ sums.T @ sums @ bread)

    # Explicitly fail on a rank-deficient design.
    np.savetxt(rows, np.c_[y, group, group], fmt="%d", delimiter=",")
    result = subprocess.run(
        ["target/release/irt", "dif", "logistic", rows],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode and "rank deficient" in result.stderr

    # Compare CSV and JSON omissions on observed LSAT responses.
    sample = x[::97].astype(object)
    sample[:, 0] = None
    js = Path(tmp) / "rows.json"
    js.write_text(json.dumps(sample.tolist()))
    rows.write_text(
        "".join(
            ",".join([token, *map(str, row[1:])]) + "\n"
            for row, token in zip(sample, ["", "NaN", "NA", "."] * 3)
        )
    )
    assert run("target/release/irt", "eap", bank, rows) == run(
        "target/release/irt", "eap", bank, js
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


result = json.loads(RESULT.read_text())
for name, h in result["sha256"].items():
    assert sha(Path("data") / name) == h and h in Path("data/MANIFEST.md").read_text()
assert result["runs"] >= 7
for engine in result["engines"].values():
    for mode in ("compute", "wall"):
        times = engine[mode + "_s"]
        assert len(times) == result["runs"] and min(times) > 0
        med = statistics.median(times)
        assert med == engine["median_" + mode + "_s"]
        assert (
            engine[mode + "_ratio"]
            == med / result["engines"]["Rust"]["median_" + mode + "_s"]
        )
    assert max(engine["max_abs_vs_rust"]) <= 1e-10

x = prepare()
assert x.sum(0).tolist() == result["positives"]
assert np.bincount(x.sum(1)).tolist() == result["histogram"]
assert sha(Path("target/indicators.csv")) == result["uncompressed_sha256"]
expected = np.r_[result["steps"], result["se"], result["eap"]]
for exe in ["target/release/kernel", "target/reference"]:
    _, _, got = measure(exe, [exe])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def check_rasch(path, names):
    n = len(names)
    values = np.genfromtxt(
        path, delimiter=",", names=True, deletechars="", replace_space=" "
    )
    data = np.stack([values[name] for name in names], axis=1).astype(int)
    fit = json.loads(
        run(
            "target/release/irt",
            "rasch",
            str(n),
            path,
            "48",
            "--columns",
            ",".join(names),
        )
    )
    b = np.array(fit["steps"])
    patterns, freq = np.unique(data, axis=0, return_counts=True)
    t, w = roots_hermitenorm(48)
    p = expit(t[:, None] - b)
    likelihood = (
        np.exp(patterns @ np.log(p.T) + (1 - patterns) @ np.log1p(-p.T)) * w / w.sum()
    )
    mass = likelihood.sum(1)
    post = likelihood / mass[:, None]
    np.testing.assert_allclose(
        freq @ np.log(mass), fit["log_likelihood"], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(freq @ (post @ p - patterns) / freq.sum(), 0, atol=1e-11)
    mean = post @ t
    sd = np.sqrt(post @ (t * t) - mean**2)
    for key, ref in [("eap_by_total", mean), ("sd_by_total", sd)]:
        np.testing.assert_allclose(
            np.array(fit[key])[patterns.sum(1)], ref, atol=1e-10, rtol=0
        )

    # Central differences of the marginal score provide an independent Hessian.
    def grad(b):
        p = expit(t[:, None] - b)
        prob = np.exp(patterns @ np.log(p.T) + (1 - patterns) @ np.log1p(-p.T)) * w
        return freq @ ((prob / prob.sum(1)[:, None]) @ p - patterns)

    eps = 1e-5
    h = np.stack([(grad(b - d) - grad(b + d)) / (2 * eps) for d in eps * np.eye(n)])
    np.testing.assert_allclose(
        np.linalg.inv(h).ravel(), fit["covariance"], rtol=0, atol=1e-10
    )
    readme = Path("README.md").read_text()
    se = np.sqrt(np.diag(np.linalg.inv(h)))
    for name, total, step, error in zip(names, data.sum(0), b, se):
        assert (
            f"| {name} | {total:,} | {total / len(data):.2%} | {step:.5f} | {error:.5f} |"
            in readme
        )
    print(path, "rows", len(data), "totals", data.sum(0), "steps", b)
    return fit


check_rasch("data/lsat.csv", [f"Item {i}" for i in range(1, 6)])
check_rasch("data/sipp1991_401k.csv", ["db", "p401", "pira", "hown"])
fit = check_rasch("data/indicators.csv.gz", NAMES)
np.testing.assert_allclose(fit["steps"], result["steps"], rtol=0, atol=1e-10)
assert table(result) in Path("README.md").read_text()
print("External numerical and empirical checks passed")
