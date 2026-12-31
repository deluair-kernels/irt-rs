# Codebase ledger

## Verified 2026-12-30 (America/New_York)

| Path | Responsibility and checks |
| --- | --- |
| `crates/irt-core/src/lib.rs` | Five item families, category derivatives and matrix sweep. Corrected pivot-row sign and checked Lord's statistic with correlated parameters. |
| `crates/irt-core/src/fit.rs` | Pattern-weighted EM, item scoring and persistent MH–Robbins–Monro chains. Analytic item gradients and second derivatives checked by central differences. |
| `crates/irt-core/src/score.rs` | Hermite Jacobi eigensolver, log posterior, scalar block cache, score equations, information and CAT. Checked Gaussian moments, cache parity, missing responses, information additivity and exclusion of administered items. |
| `crates/irt-core/src/stats.rs` | S-X² rest-score convolution, Mantel–Haenszel, nested logistic fits and Lord's test. Compared with direct pattern enumeration, hypergeometric moments and independent SciPy optimization. |
| `crates/irt-cli/src/main.rs` | Bank and row parsing, calibration, scoring and diagnostic output. Parameters use predictor-scale steps. |
| `benchmarks/` | Rust and Clang in-process timers, SciPy/NumPy checks and [measured results](../benchmarks/results.json). |

`scripts/verify.sh` exited 0. No hosted workflows. Formatting, Clippy with warnings denied, release build, five Rust tests and external numerical gates passed. Rasch EM steps matched direct marginal optimization within 0.00003. Seeded MH estimates from zero starts matched within 0.08. MAP, finite MLE and WLE matched scalar root finding within 0.00000002. Two-factor EAP matched direct product quadrature within 1e-12. Both calibrators improved the initial mixed-model likelihood while retaining structural zeros. This last check uses ordered sums of pairs of LSAT responses solely to exercise the numerical paths.

Verified against [the ltm LSAT data file](https://raw.githubusercontent.com/cran/ltm/master/data/LSAT.rda) on 2026-12-30. SHA-256 `182ea88c662b1deebb42091750c07e5ad6d532bf880dbb33b7482715fa4034b2`. Item totals are 924, 709, 553, 763 and 870 across 1,000 rows. The benchmark retains the 32 binary pattern counts in item order, including two zeros. The item-based contrast used to check DIF arithmetic has no demographic interpretation.

Open validation limits as of 2026-12-30 include long-form calibration performance and external validation of multidimensional WLE and MHRM parameter recovery. See the [README](../README.md) for model constraints.

## Verified 2026-12-31 (America/New_York)

The M4 measurements in [results.json](../benchmarks/results.json) supersede the M5 Max repeated LSAT scoring run. The [manifest](../data/MANIFEST.md) pins the three inputs. Direct comparisons with the replication DTA matched all SIPP values. The UCI extract preserves 253,680 survey records and all 64 observed binary patterns. LSAT now comes from the exported ltm rows.

| Path | Verified change and method |
| --- | --- |
| `crates/irt-cli/src/lib.rs` | Selected CSV headers, gzip, JSON arrays and missing cells. The single-digit reader validates separators and row widths before accepting a file. CSV and JSON omissions gave identical EAP results. |
| `crates/irt-core/src/rasch.rs` | Complete unit-slope MML-EM uses score frequencies and item totals. Packed accumulation resets after 255 rows to prevent carry between item counts. Direct pattern integration checked likelihood and posterior moments. A central-difference Hessian checked the Louis covariance on all three extracts. |
| `crates/irt-core/src/score.rs`, `lib.rs`, `fit.rs` | Scalar Rasch EAP uses raw-score sufficiency only for common positive unit loadings and complete responses. Missing values use the log posterior. Tail log masses avoid taking the log of underflowed probabilities. Calibration rejects constant items. Block directions use bounded stack storage. |
| `crates/irt-core/src/inference.rs`, `stats.rs` | DIF uses a scaled SVD rank check. Observation-space calculations independently checked coefficient covariance for model, HC0–HC3, CRV1–CRV3 and Bartlett HAC. The paired bootstrap check verifies positive SEs and reproducibility with the same seed. Row blocks used for covariance checks have no sampling-design interpretation. |
| `benchmarks/` | Rust, Clang, NumPy/SciPy, R and native StataNow SE each ran once for warmup and nine measured times. At 32 nodes Stata EAP missed the absolute threshold. At 48 nodes every measured step, SE and EAP agreed within 1e-10. Compute excludes startup and file reading. Wall includes startup, parsing, validation and summary output. |
| `scripts/verify.sh` | Default local gate checks builds, Rust tests, independent calculations and the recorded report. Explicit `--benchmark` refreshes the timing file. No hosted workflow. |

Open limits on 2026-12-31. The speed comparison covers complete short binary Rasch forms. General EM and MHRM lack item covariance. Multidimensional WLE and MHRM recovery remain externally unverified. Neither survey example establishes measurement validity or accounts for sampling weights.
