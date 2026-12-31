"""NumPy/SciPy sufficient-statistic EM and observed information."""

import time

import numpy as np
from scipy.special import expit, softmax

x = np.loadtxt("target/indicators.csv", skiprows=1, delimiter=",", dtype=np.uint8)
t, logw = np.loadtxt("target/grid.txt").T
k = x.shape[1]
start = time.perf_counter()
raw = x.sum(axis=1, dtype=np.intp)
hist = np.bincount(raw, minlength=k + 1)
totals = x.sum(axis=0, dtype=float)
b = np.zeros(k)
change = np.inf
for _ in range(501):
    base = logw - np.logaddexp(0, t[:, None] - b).sum(1)
    post = softmax(base + np.outer(np.arange(k + 1), t), axis=1)
    counts = hist @ post
    if change <= 1e-12:
        break
    old = b.copy()
    for _ in range(50):
        p = expit(t[:, None] - b)
        step = np.clip((counts @ p - totals) / (counts @ (p * (1 - p))), -2, 2)
        b += step
        if abs(step).max() < 1e-13:
            break
    change = abs(old - b).max()
else:
    raise ArithmeticError("EM failed")
p = expit(t[:, None] - b)
m = post @ p
info = (
    np.diag(counts @ (p * (1 - p)))
    - p.T @ (counts[:, None] * p)
    + m.T @ (hist[:, None] * m)
)
cov = np.linalg.inv(info)
eap = post @ t
scores = eap[raw]
elapsed = time.perf_counter() - start
assert np.array_equal(scores, eap[x.sum(1)])
print(*np.r_[elapsed, b, np.sqrt(cov.diagonal()), eap], sep="\n")
