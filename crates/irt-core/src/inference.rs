use super::*;
use nalgebra::{Matrix4, Vector4};
use std::collections::BTreeMap;

pub enum DifVariance<'a> {
    Model,
    HC0,
    HC1,
    HC2,
    HC3,
    CRV1(&'a [usize]),
    CRV2(&'a [usize]),
    CRV3(&'a [usize]),
    Bartlett(usize),
    Bootstrap { replicates: usize, seed: u64 },
}

/// Full logistic DIF model, order [intercept, match, focal, match*focal].
/// Returns the fit and symmetric coefficient covariance.
pub fn logistic_inference(
    y: &[u8],
    group: &[u8],
    z: &[f64],
    method: DifVariance<'_>,
) -> Result<(LogisticDif, [f64; 16])> {
    use DifVariance::*;
    let fit = logistic_dif(y, group, z)?;
    let n = y.len();
    if n <= 4 {
        return Err("insufficient residual degrees of freedom");
    }
    let mut meat = Matrix4::zeros();
    if let Bootstrap { replicates, seed } = method {
        if replicates < 2 {
            return Err("need at least two bootstrap draws");
        }
        let mut rng = fit::Rng(seed);
        let (mut yy, mut gg, mut zz) = (vec![0; n], vec![0; n], vec![0.; n]);
        let mut avg = Vector4::zeros();
        for r in 1..=replicates {
            for i in 0..n {
                let j = ((rng.uniform() * n as f64) as usize).min(n - 1);
                yy[i] = y[j];
                gg[i] = group[j];
                zz[i] = z[j];
            }
            let diff = Vector4::from(logistic_dif(&yy, &gg, &zz)?.coefficients) - avg;
            avg += diff / r as f64;
            meat += diff * diff.transpose() * ((r - 1) as f64 / r as f64);
        }
        return Ok((
            fit,
            (meat / (replicates - 1) as f64)
                .as_slice()
                .try_into()
                .unwrap(),
        ));
    }
    let mut info = Matrix4::zeros();
    let mut scores = Vec::with_capacity(n);
    let row = |i: usize| {
        let h = group[i] as f64;
        let a = Vector4::new(1., z[i], h, h * z[i]);
        let p = logistic(dot(&fit.coefficients, a.as_slice()));
        (a, p)
    };
    for (i, &response) in y.iter().enumerate() {
        let (a, p) = row(i);
        scores.push(a * (response as f64 - p));
        info += a * a.transpose() * (p * (1. - p));
    }
    let factor = info.cholesky().ok_or("singular DIF information")?;
    let bread = factor.inverse();
    match method {
        Model => meat = info,
        HC0 | HC1 | HC2 | HC3 => {
            for (i, s) in scores.iter().enumerate() {
                let (a, p) = row(i);
                let d = 1. - p * (1. - p) * a.dot(&(bread * a));
                if matches!(method, HC2 | HC3) && d <= 1e-12 {
                    return Err("unit leverage");
                }
                meat += s
                    * s.transpose()
                    * match method {
                        HC1 => n as f64 / (n - 4) as f64,
                        HC2 => 1. / d,
                        HC3 => 1. / (d * d),
                        _ => 1.,
                    };
            }
        }
        Bartlett(lag) => {
            if lag >= n {
                return Err("invalid HAC lag");
            }
            for (i, s) in scores.iter().enumerate() {
                meat += s * s.transpose();
                for j in 1..=lag.min(i) {
                    let m = s * scores[i - j].transpose();
                    meat += (m + m.transpose()) * (1. - j as f64 / (lag + 1) as f64);
                }
            }
        }
        CRV1(ids) | CRV2(ids) | CRV3(ids) => {
            if ids.len() != n {
                return Err("cluster length mismatch");
            }
            let mut clusters = BTreeMap::new();
            for (i, &id) in ids.iter().enumerate() {
                let (a, p) = row(i);
                let (s, h) = clusters
                    .entry(id)
                    .or_insert((Vector4::zeros(), Matrix4::zeros()));
                *s += scores[i];
                *h += a * a.transpose() * (p * (1. - p));
            }
            let g = clusters.len();
            if g < 2 {
                return Err("need multiple clusters");
            }
            // Apply the block hat adjustment in coefficient space so no
            // cluster-size squared matrix is materialized.
            let l = factor.l();
            let inv = l.try_inverse().ok_or("singular cluster adjustment")?;
            for (_, (mut s, h)) in clusters {
                if !matches!(method, CRV1(_)) {
                    let eig = (Matrix4::identity() - inv * h * inv.transpose()).symmetric_eigen();
                    if eig.eigenvalues.min() <= 1e-12 {
                        return Err("singular cluster leverage");
                    }
                    let power = if matches!(method, CRV2(_)) { -0.5 } else { -1. };
                    let adj = eig.eigenvalues.map(|v| v.powf(power));
                    s = l
                        * eig.eigenvectors
                        * Matrix4::from_diagonal(&adj)
                        * eig.eigenvectors.transpose()
                        * inv
                        * s;
                }
                meat += s * s.transpose();
            }
            if matches!(method, CRV1(_)) {
                meat *= g as f64 / (g - 1) as f64 * (n - 1) as f64 / (n - 4) as f64
            }
            if matches!(method, CRV3(_)) {
                meat *= (g - 1) as f64 / g as f64
            }
        }
        Bootstrap { .. } => unreachable!(),
    }
    let cov = bread * meat * bread;
    if cov.iter().any(|x| !x.is_finite()) || cov.diagonal().min() < 0. {
        return Err("invalid covariance");
    }
    Ok((fit, cov.as_slice().try_into().unwrap()))
}
