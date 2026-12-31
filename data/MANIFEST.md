# Empirical inputs

Verified 2026-12-31. Dimensions exclude headers. SHA-256 values refer to the exact committed bytes, including compression where applicable. These source datasets retain their original terms.

| File | Vintage and source | Rows | Columns | SHA-256 |
| --- | --- | ---: | ---: | --- |
| [lsat.csv](lsat.csv) | LSAT Section VI, CRAN ltm snapshot retrieved 2026-12-31 | 1,000 | 5 | `82d16f59bd5fbe3351e29b61102e8197c68b23e36c554c831b02796d0fc5315e` |
| [sipp1991_401k.csv](sipp1991_401k.csv) | 1991 SIPP 401(k) analysis sample | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| [indicators.csv.gz](indicators.csv.gz) | CDC Diabetes Health Indicators, UCI dataset 891, metadata updated 2023-11-03 | 253,680 | 6 | `480df1306e28d332db9c1828c4af4ca1336be88454f3f426c21f7049ec5f0283` |

## LSAT

[ltm documentation](https://rdrr.io/cran/ltm/man/LSAT.html) and [R data object](https://raw.githubusercontent.com/cran/ltm/master/data/LSAT.rda). Source SHA-256 `182ea88c662b1deebb42091750c07e5ad6d532bf880dbb33b7482715fa4034b2`. Loaded the LSAT object in R and exported with `write.csv(LSAT, "data/lsat.csv", row.names=FALSE, quote=FALSE)`. All five binary items and original row order retained. The date above identifies the snapshot. Administration year could not be confirmed.

## SIPP

Copied the staged `sipp1991_401k.csv` unchanged. All column names, row positions and values match the [replication DTA](https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta), SHA-256 `1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2`, verified with pandas. The CLI selects only db, p401, pira and hown for the binary example. See the [401(k) replication documentation](https://docs.doubleml.org/stable/api/generated/doubleml.datasets.fetch_401K.html).

## CDC indicators

[UCI repository entry](https://doi.org/10.24432/C53919), [metadata](https://archive.ics.uci.edu/api/dataset?id=891), [source CSV](https://archive.ics.uci.edu/static/public/891/data.csv) and [Alex Teboul's upstream BRFSS preparation](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset). Credit to CDC BRFSS and the data preparers. The UCI release date identifies the extract. The survey wave could not be confirmed from the CSV.

Source SHA-256 `9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964`. The source has 253,680 rows, 23 columns and 253,680 distinct IDs. Kept HighBP, HighChol, Stroke, HeartDiseaseorAttack, DiffWalk and Diabetes_binary in that order. Removed IDs and other columns, retained every row in source order, checked all six fields for binary completeness, and wrote integer CSV with LF endings and a header. Uncompressed SHA-256 `5705f8613ff7bb0edd2ed36d4204f1efdf9edd6a456816919770c14ad46cd93f`. Compressed with Python 3.12 gzip, mtime zero. Repeated patterns are observed records. No replication, imputation, weighting or resampling enters the benchmark.
