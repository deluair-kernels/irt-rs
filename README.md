# irt-rs

Rust library and CLI for unidimensional and multidimensional item response theory. Calibrate Rasch, 2PL, 3PL, graded response and generalized partial credit models. Score examinees, inspect item fit and information, test for DIF and select the next CAT item.

## Run on the included data

```sh
cargo build --release --locked
irt=target/release/irt
items='Item 1,Item 2,Item 3,Item 4,Item 5'
$irt rasch 5 data/lsat.csv 48 --columns "$items"
$irt rasch 4 data/sipp1991_401k.csv 48 --columns db,p401,pira,hown
$irt rasch 6 data/indicators.csv.gz 48 --columns HighBP,HighChol,Stroke,HeartDiseaseorAttack,DiffWalk,Diabetes_binary

# General EM followed by individual EAP scores
for i in 1 2 3 4 5; do echo 'rasch 1 0 0'; done > target/initial.bank
$irt em target/initial.bank data/lsat.csv 48 500 --columns "$items" > target/lsat.bank
$irt eap target/lsat.bank data/lsat.csv 48 --columns "$items" > target/eap.csv
$irt info target/lsat.bank 0
```

## Empirical results

[Input files, provenance and checksums](data/MANIFEST.md). Each fit uses unit slopes, a standard normal prior and 48 Gauss–Hermite nodes. The tables show unweighted sample counts, observed proportions, estimated steps and model-based standard errors from inverse observed information.

### LSAT Section VI, 1,000 respondents

Item 3 had the fewest correct answers and the highest estimated difficulty. With a unit slope, each step is the theta value at which success probability reaches 0.5.

| Item | Correct | Share | Step | SE |
| --- | ---: | ---: | ---: | ---: |
| Item 1 | 924 | 92.40% | -2.87197 | 0.12875 |
| Item 2 | 709 | 70.90% | -1.06303 | 0.08211 |
| Item 3 | 553 | 55.30% | -0.25761 | 0.07659 |
| Item 4 | 763 | 76.30% | -1.38806 | 0.08650 |
| Item 5 | 870 | 87.00% | -2.21878 | 0.10483 |

### SIPP 1991, 9,915 observations

| Field | Ones | Share | Step | SE |
| --- | ---: | ---: | ---: | ---: |
| db | 2,687 | 27.10% | 1.18692 | 0.02662 |
| p401 | 2,594 | 26.16% | 1.24339 | 0.02685 |
| pira | 2,401 | 24.22% | 1.36449 | 0.02740 |
| hown | 6,298 | 63.52% | -0.66816 | 0.02502 |

### UCI CDC indicators, 253,680 observations

| Field | Ones | Share | Step | SE |
| --- | ---: | ---: | ---: | ---: |
| HighBP | 108,829 | 42.90% | 0.34660 | 0.00488 |
| HighChol | 107,591 | 42.41% | 0.37109 | 0.00488 |
| Stroke | 10,292 | 4.06% | 3.65428 | 0.01064 |
| HeartDiseaseorAttack | 23,893 | 9.42% | 2.67740 | 0.00751 |
| DiffWalk | 42,675 | 16.82% | 1.92149 | 0.00610 |
| Diabetes_binary | 35,346 | 13.93% | 2.17789 | 0.00650 |

The two survey examples exercise binary response processing. These fits assume local independence and a single latent trait. Neither assumption has been established for these indicators. No survey weights or sampling-design corrections were applied. Do not use these scores for clinical decisions or population estimates.

## Same-host benchmark

[Raw measurements and versions](benchmarks/results.json), 2026-12-31, Apple M4, 10 CPU cores, 16 GiB. Each fresh process fits the complete six-item CDC extract and generates all 253,680 EAP scores. Nine measured launches per engine followed one discarded launch per engine. The harness rotates launch order and limits BLAS to one thread.

| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max Δ step | Max Δ SE | Max Δ EAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 0.4621 | 4.9695 | 1.00× | 1.00× | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| Clang | 0.7910 | 11.7730 | 1.71× | 2.37× | 4.441e-16 | 5.204e-18 | 4.441e-15 |
| NumPy/SciPy | 5.1864 | 155.3281 | 11.22× | 31.26× | 4.441e-16 | 8.674e-18 | 4.885e-15 |
| R | 7.0000 | 162.6980 | 15.15× | 32.74× | 1.110e-15 | 6.072e-18 | 4.441e-15 |
| Stata | 4637.0000 | 5538.0630 | 10034.97× | 1114.42× | 6.590e-13 | 1.579e-15 | 4.066e-13 |

Times are medians. Ratios divide each median by Rust’s median. Δ is the maximum absolute difference from the first measured Rust run over all nine runs, covering six steps, six standard errors and all seven EAP values by total. Each implementation verifies that person scores agree within each total. The acceptance threshold is 1e-10.

Compute starts after input parsing and includes summarization, calibration, covariance and scoring. Rust, C, NumPy/SciPy and R use specialized sufficient-statistic EM with the quadrature grid prepared before timing. Rust uses native release code and Clang uses `-O3 -mcpu=native`. The C reader expects this exact integer CSV layout. R uses elapsed process time with millisecond resolution. StataNow 19.5 SE times its own general `irt 1pl` command with discrimination constrained to one, fixed quadrature and `predict, latent` using `timer on 1`. Its timer includes model setup and optimization. The large Stata ratio is specific to this command and workload.

Wall time spans process launch through exit, including reading the same plain CSV, checks and summary output. Decompression and compilation happen once outside all runs. Wall times depend on the parser and startup costs. These results apply only to complete short Rasch forms.

## Inputs and commands

A bank has one item per line with four whitespace-separated fields. Supply the model (`rasch`, `2pl`, `3pl`, `grm` or `gpcm`), comma-separated loadings, comma-separated steps and guessing probability. Use zero guessing outside 3PL. For a unidimensional unit-slope calibration, initialize with `rasch 1 0 0` per item.

Response files accept headerless CSV in bank order, CSV with a header and a final `--columns name1,name2` selection, or a JSON array of row arrays. Both formats support gzip via `.gz`. Categories start at zero. Empty CSV cells, periods, NA, N/A, NaN, null and JSON null mark missing responses. Use a string for NaN in JSON. General EM and posterior scoring omit missing responses.

| Command | Output |
| --- | --- |
| `rasch WIDTH FILE [order]` | JSON with steps, row-major covariance, EAP and posterior SD indexed by total, log likelihood and iterations. Complete binary forms only |
| `em BANK FILE [order] [iterations]` | Fitted bank with marginal likelihood and convergence on stderr |
| `mhrm BANK FILE 0 [iterations]` | Fitted bank and MH acceptance rate. The order argument is ignored |
| `eap BANK FILE [order]`, `map BANK FILE`, `mle BANK FILE`, `wle BANK FILE` | One theta vector per line |
| `info BANK THETA` | Row-major test information for a comma-separated theta |
| `sx2 BANK FILE [order]` | Statistic, degrees of freedom, retained and excluded interior score rows per item |
| `dif mh CSV`, `dif logistic CSV` | Common odds ratio and corrected chi-square, or uniform, interaction and joint likelihood-ratio statistics |
| `dif logistic CSV METHOD [argument]` | JSON with full-model coefficients, SEs and covariance in intercept, match, focal, interaction order |

DIF takes complete headerless CSV with response, group and matching score. Response and group are binary with group 1 focal. MH requires nonnegative integer strata. Logistic DIF accepts continuous scores and rejects rank-deficient designs by SVD after rescaling.

Logistic variance methods include `model`, `hc0` through `hc3`, `hac LAG` (Bartlett weights in input order) and `bootstrap REPLICATES` (pairs, CLI seed 1). A failed resample aborts the estimate. For `crv1`, `crv2` or `crv3` append a fourth integer cluster column. CRV1 applies the group and residual degrees-of-freedom correction. CRV2 and CRV3 adjust weighted residuals using the inverse square root and inverse of each cluster’s residual projection block. CRV3 also multiplies the covariance by (G−1)/G. These are linearized logistic sandwich estimates. The likelihood-ratio statistics remain unadjusted.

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

## Limits

Up to eight dimensions and 32 categories per item. Quadrature allows 2–100 nodes per axis and at most one million joint points. Memory grows with joint points times total categories. Use MHRM for large grids. Nonzero initial loadings are free outside Rasch. Zeros stay fixed. Supply an identified loading structure and inspect convergence, mixing and sensitivity to starts. The library does not automatically rotate factors or estimate group linking transformations.

S-X² requires complete rows. Extreme response patterns can have no finite MLE. Singular information or failed score iterations return errors. DIF and fit routines return statistics and degrees of freedom without p-values.

The specialized `rasch_fit` path supports 1–512 items, requires variation in every item and uses a zero start. It collapses the E-step by total score, solves the item M-steps by Newton updates and applies Louis’ identity for observed information. `Posterior::moments` gives the full conditional covariance for general banks. Posterior SDs condition on the supplied item parameters. General EM and MHRM do not provide item covariance. External multidimensional WLE recovery, long-form throughput and operational high-stakes use remain unverified.

## Local verification

```sh
./scripts/verify.sh
./scripts/verify.sh --benchmark
```

The default checks formatting, Clippy, release builds, Rust tests, independent SciPy calculations, data hashes, measured medians and README parity without replacing results. It needs a recent stable Rust toolchain, Clang and Python with NumPy and SciPy. Set `PYTHON` to an interpreter or use the uv fallback. The benchmark option replaces the JSON and prints the table to copy into this README. It additionally needs the macOS benchmark environment, R and licensed Stata SE. Override `RSCRIPT` and `STATA` for alternate installations. No hosted CI.

[MIT license](LICENSE) for code.
