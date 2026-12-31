use super::*;

#[derive(Debug, Clone, Copy)]
pub struct ChiSquare {
    pub statistic: f64,
    pub df: usize,
}
#[derive(Debug)]
pub struct MantelHaenszel {
    pub odds_ratio: f64,
    pub test: ChiSquare,
}
fn groups(y: &[u8], group: &[u8], n: usize) -> Result<()> {
    if y.len() != n || group.len() != n || n == 0 || y.iter().chain(group).any(|&v| v > 1) {
        return Err("expected paired binary observations");
    }
    Ok(())
}
pub fn mantel_haenszel(y: &[u8], group: &[u8], strata: &[usize]) -> Result<MantelHaenszel> {
    groups(y, group, strata.len())?;
    let mut tables = std::collections::BTreeMap::new();
    for ((&s, &v), &g) in strata.iter().zip(y).zip(group) {
        tables.entry(s).or_insert([0f64; 4])[(2 * g + v) as usize] += 1.
    }
    let (mut num, mut den, mut delta, mut var) = (0., 0., 0., 0.);
    for &[a, b, c, d] in tables.values() {
        let n = a + b + c + d;
        if n <= 1. {
            continue;
        }
        num += a * d / n;
        den += b * c / n;
        delta += d - (c + d) * (b + d) / n;
        var += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1.))
    }
    if var <= 0. || den == 0. {
        return Err("undefined common odds ratio");
    }
    Ok(MantelHaenszel {
        odds_ratio: num / den,
        test: ChiSquare {
            statistic: (delta.abs() - 0.5).max(0.).powi(2) / var,
            df: 1,
        },
    })
}
pub fn lord(first: &[f64], second: &[f64], cov1: &[f64], cov2: &[f64]) -> Result<ChiSquare> {
    let n = first.len();
    if n == 0
        || n != second.len()
        || cov1.len() != n * n
        || cov2.len() != n * n
        || first
            .iter()
            .chain(second)
            .chain(cov1)
            .chain(cov2)
            .any(|x| !x.is_finite())
    {
        return Err("invalid parameter or covariance dimensions");
    }
    for c in [cov1, cov2] {
        for i in 0..n {
            for j in 0..i {
                if (c[i * n + j] - c[j * n + i]).abs() > 1e-10 {
                    return Err("asymmetric covariance");
                }
            }
        }
    }
    let mut m: Vec<_> = cov1.iter().zip(cov2).map(|(x, y)| x + y).collect();
    invert(&mut m, n)?;
    let diff: Vec<_> = first.iter().zip(second).map(|(x, y)| x - y).collect();
    Ok(ChiSquare {
        statistic: quadratic(&m, &diff),
        df: n,
    })
}
#[derive(Debug)]
pub struct LogisticDif {
    pub uniform: ChiSquare,
    pub interaction: ChiSquare,
    pub joint: ChiSquare,
    pub coefficients: [f64; 4],
}
pub fn logistic_dif(y: &[u8], group: &[u8], matching: &[f64]) -> Result<LogisticDif> {
    groups(y, group, matching.len())?;
    if matching.iter().any(|v| !v.is_finite()) || y.len() < 4 {
        return Err("invalid matching scores or sample size");
    }
    let center = matching.iter().sum::<f64>() / y.len() as f64;
    let scale = matching
        .iter()
        .map(|z| (z - center).abs())
        .fold(0., f64::max);
    if scale == 0. || !scale.is_finite() {
        return Err("constant or invalid matching score");
    }
    let standardized: Vec<_> = matching.iter().map(|z| (z - center) / scale).collect();
    let matching = &standardized;
    let design = nalgebra::DMatrix::from_fn(y.len(), 4, |i, j| {
        let h = group[i] as f64;
        [1., matching[i], h, h * matching[i]][j]
    });
    let singular = design.svd(false, false).singular_values;
    if singular.min() <= singular.max() * 1e-10 {
        return Err("rank deficient DIF design");
    }
    let mut beta = [0.; 4];
    let mut ll = [0.; 3];
    for n in 2..=4 {
        for it in 0..100 {
            let mut info = [0.; 16];
            let mut g = [0.; 4];
            let mut obj = 0.;
            for ((&v, &h), &z) in y.iter().zip(group).zip(matching) {
                let h = h as f64;
                let a = [1., z, h, z * h];
                let x = dot(&beta, &a);
                let p = logistic(x);
                obj += v as f64 * x - x.max(0.) - (-x.abs()).exp().ln_1p();
                for i in 0..n {
                    g[i] += a[i] * (v as f64 - p)
                }
                outer(&mut info[..n * n], &a[..n], p * (1. - p))
            }
            invert(&mut info[..n * n], n)?;
            let mut step = [0.; 4];
            let mut scale = 1f64;
            for i in 0..n {
                step[i] = dot(&info[i * n..][..n], &g);
                scale = scale.max(step[i].abs())
            }
            if dot(&step, &step) < 1e-18 {
                ll[n - 2] = obj;
                break;
            }
            if it == 99 {
                return Err("logistic regression did not converge");
            }
            for i in 0..n {
                beta[i] += step[i] / scale
            }
        }
    }
    let test = |i: usize, j: usize| ChiSquare {
        statistic: (2. * (ll[j] - ll[i])).max(0.),
        df: j - i,
    };
    for i in [1, 3] {
        beta[i] /= scale;
        beta[i - 1] -= center * beta[i];
    }
    Ok(LogisticDif {
        uniform: test(0, 1),
        interaction: test(1, 2),
        joint: test(0, 2),
        coefficients: beta,
    })
}
#[derive(Debug)]
pub struct ItemFit {
    pub test: ChiSquare,
    pub retained_rows: usize,
    pub excluded_rows: usize,
}
pub fn sx2(
    bank: &[Item],
    x: &[u8],
    item: usize,
    grid: &Grid,
    min_expected: f64,
) -> Result<ItemFit> {
    if validate(bank, x)? != grid.d
        || item >= bank.len()
        || x.contains(&NA)
        || min_expected <= 0.
        || !min_expected.is_finite()
    {
        return Err("S-X2 requires complete rows, valid item, grid and cell minimum");
    }
    let k = bank[item].categories();
    let max: usize = bank.iter().map(|b| b.categories() - 1).sum();
    let mut obs = vec![0.; (max + 1) * k];
    let mut expected = obs.clone();
    for row in x.chunks_exact(bank.len()) {
        let s: usize = row.iter().map(|&v| v as usize).sum();
        obs[s * k + row[item] as usize] += 1.
    }
    // Convolve the rest-score polynomial conditional on each quadrature node.
    let mut rest = vec![0.; max + 1];
    for (t, w) in grid.points() {
        rest.fill(0.);
        rest[0] = 1.;
        let mut end = 0;
        for (i, b) in bank.iter().enumerate() {
            if i == item {
                continue;
            }
            let r = b.curve(t);
            end += b.categories() - 1;
            for j in (0..=end).rev() {
                rest[j] = (0..b.categories().min(j + 1))
                    .map(|h| rest[j - h] * r.p[h])
                    .sum()
            }
        }
        let r = bank[item].curve(t);
        for s in 0..=end {
            for j in 0..k {
                expected[(s + j) * k + j] += w * rest[s] * r.p[j]
            }
        }
    }
    let (mut stat, mut df, mut kept, mut excluded) = (0., 0usize, 0, 0);
    for s in 1..max {
        let o = &obs[s * k..][..k];
        let e = &expected[s * k..][..k];
        let n = o.iter().sum::<f64>();
        if n == 0. {
            continue;
        }
        let factor = n / e.iter().sum::<f64>();
        if !factor.is_finite() {
            return Err("zero expected score mass");
        }
        let mut cells = [(0., 0.); K];
        let mut m = 0;
        for j in 0..k {
            cells[m].0 += o[j];
            cells[m].1 += e[j] * factor;
            if cells[m].1 >= min_expected {
                m += 1
            }
        }
        if m < 2 {
            excluded += 1;
            continue;
        }
        if m < k {
            cells[m - 1].0 += cells[m].0;
            cells[m - 1].1 += cells[m].1
        }
        for &(a, b) in &cells[..m] {
            stat += (a - b).powi(2) / b
        }
        df += m - 1;
        kept += 1
    }
    let p = bank[item].free_parameters();
    if df <= p {
        return Err("insufficient S-X2 degrees of freedom");
    }
    Ok(ItemFit {
        test: ChiSquare {
            statistic: stat,
            df: df - p,
        },
        retained_rows: kept,
        excluded_rows: excluded,
    })
}
