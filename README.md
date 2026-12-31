# irt-rs

Unidimensional and multidimensional item response theory in Rust. The core and CLI use the standard library only. MIT licensed.

## Build and run

Use a current stable Rust toolchain. The local verification script also needs Clang, rustfmt, Clippy and uv. It resolves NumPy and SciPy in an isolated Python environment.

```sh
cargo build --release
target/release/irt em initial.bank responses.csv 31 500 > fitted.bank
target/release/irt eap fitted.bank responses.csv 31
target/release/irt info fitted.bank 0
scripts/verify.sh
```

A bank has one item per line, with four whitespace-separated fields. Supply the model (`rasch`, `2pl`, `3pl`, `grm` or `gpcm`), comma-separated loadings, comma-separated steps and guessing probability. Use zero guessing outside 3PL. For a unidimensional unit-slope Rasch calibration, initialize each item with `rasch 1 0 0`. Response files are headerless CSV, one person per row, in bank order. Categories start at zero. A period marks a missing response.

| Command | Output |
| --- | --- |
| `em BANK CSV [order] [iterations]` | Fitted bank, with marginal likelihood and convergence on stderr |
| `mhrm BANK CSV 0 [iterations]` | Fitted bank and MH acceptance rate. The order argument is ignored |
| `eap BANK CSV [order]`, `map BANK CSV`, `mle BANK CSV`, `wle BANK CSV` | One theta vector per line |
| `info BANK THETA` | Row-major test information matrix for a comma-separated theta |
| `sx2 BANK CSV [order]` | Statistic, degrees of freedom, retained and excluded interior score rows per item |
| `dif mh CSV`, `dif logistic CSV` | Common odds ratio and corrected chi-square, or uniform, interaction and joint likelihood-ratio statistics |

DIF input columns are binary response, binary group and nonnegative integer matching stratum. Group 1 is focal. The library also accepts continuous logistic matching scores. Lord's test and CAT selection are library APIs.

## Library

Add `irt-core` as a path dependency pointing to `crates/irt-core`. Reuse the grid and scoring cache across batches. Rebuild the cache after changing the bank.

```rust
use irt_core::{Grid, Item, Result, ScalarEap};

fn score_rows(bank: &[Item], responses: &[u8], out: &mut [f64]) -> Result<()> {
    let grid = Grid::new(1, 32)?;
    let mut scorer = ScalarEap::new(bank, &grid)?;
    scorer.batch(responses, out)
}
```

Use `Posterior::eap` for vector scores, `information` on a single-item slice for IIF or a bank for TIF, and `select` with a used-item mask for the maximum trace of item information. Indices are zero-based. Missing responses use `NA`.

## Estimation and diagnostics

With linear predictor $z=a^T\theta$ and logistic function $L$, binary success probability is $c+(1-c)L(z-b)$. Steps are on the predictor scale. For a scalar discrimination $a$, a conventional difficulty $d$ corresponds to $b=ad$. Rasch fixes a unit loading vector. GRM differences adjacent cumulative probabilities $P(Y\ge j)=L(z-b_j)$ with ordered steps. GPCM normalizes $\exp(jz-\sum_{h=1}^j b_h)$ over categories.

* Bock–Aitkin marginal ML uses tensor Gauss–Hermite quadrature under independent standard normal traits. EM groups repeated response patterns, normalizes posteriors in log space and updates each item by Fisher scoring with backtracking.
* MH–Robbins–Monro uses persistent Gaussian random-walk chains, running item-block Fisher information and gain $(1+t/10)^{-0.7}$ after burn-in. The CLI uses seed 1, 50 burn-in iterations, four sweeps per iteration and proposal SD 0.6. Configure these through `MhConfig`.
* EAP integrates the posterior mean. MAP and MLE solve posterior and likelihood score equations. Warm WLE adds $J/(2I)$ in one dimension, where $I=\sum (p')^2/p$ and $J=\sum p'p''/p$ over observed items and possible categories. The vector extension contracts the third-order adjustment with inverse test information.
* S-X² integrates the convolution of rest-score probabilities conditional on theta and conditions on total score. Adjacent categories pool from low to high, with a trailing remainder merged backward. The CLI uses minimum expected count 1. Rows with fewer than two cells are excluded. Degrees of freedom subtract free item parameters.
* Logistic DIF adds group then group-by-score interaction. Mantel–Haenszel uses a continuity correction. `lord` evaluates $\Delta^T(V_1+V_2)^{-1}\Delta$ for independent estimates linked to a common scale.

## Measured scalar EAP

[Recorded timings and toolchain](benchmarks/results.json) on Apple M5 Max, nine in-process runs after one warmup. Each run scores the same 1,000 five-item [LSAT Section VI](https://rdrr.io/cran/ltm/man/LSAT.html) rows 1,000 times over 64 nodes. All implementations cache weighted pattern probabilities. Timing excludes calibration, cache construction, process startup, I/O and checksum evaluation.

| Implementation | Median per million scores | Time / Rust |
| --- | ---: | ---: |
| Rust release | 7.020 ms | 1.00× |
| Clang -O3 | 12.886 ms | 1.84× |
| NumPy with SciPy nodes | 26.673 ms | 3.80× |

All three give exactly 355469708220 for the sum of individually rounded squared scores times $10^9$ over one batch. The unrounded sums agree within $10^{-10}$. Rerunning verification replaces the JSON with local measurements.

## Limits

Up to eight dimensions and 32 categories per item. Quadrature allows 2–100 nodes per axis and at most one million joint points. Memory grows with joint points times total categories. Use MHRM for large grids. Nonzero initial loadings are free outside Rasch. Zeros stay fixed. Supply an identified loading structure and inspect convergence, mixing and sensitivity to starts. The library does not automatically rotate factors or estimate group linking transformations.

S-X² requires complete rows. Extreme response patterns can have no finite MLE. Singular information or failed score iterations return errors. DIF and fit routines return statistics and degrees of freedom without p-values. The benchmark measures repeated short-form scoring only. Long-form throughput, large-scale calibration speed and suitability for operational high-stakes testing remain unverified.
