//! Complete unit-loading Rasch forms. Conditional on total score the
//! response pattern contributes only a theta-independent factor.
use super::*;

#[derive(Debug)]
pub struct RaschFit {
    pub report: EmReport,
    pub steps: Vec<f64>,
    pub eap: Vec<f64>,
    pub posterior_sd: Vec<f64>,
    pub covariance: Vec<f64>,
}

fn tables(grid: &Grid, steps: &[f64], posterior: &mut [f64], log_mass: &mut [f64]) {
    let q = grid.nodes.len();
    // A bounded product avoids one logarithm per item and node.
    let mut odds = [0.; 8];
    let bounded = steps.len() <= 8 && steps.iter().all(|v| v.abs() < 40.);
    if bounded {
        for (v, b) in odds.iter_mut().zip(steps) {
            *v = (-b).exp();
        }
    }
    for (i, t) in grid.nodes.iter().enumerate() {
        let mut base = grid.logw[i];
        if bounded {
            let e = t[0].exp();
            base -= odds[..steps.len()]
                .iter()
                .map(|v| 1. + v * e)
                .product::<f64>()
                .ln();
        } else {
            for b in steps {
                let z = t[0] - b;
                base -= z.max(0.) + (-z.abs()).exp().ln_1p();
            }
        }
        for (s, row) in posterior.chunks_exact_mut(q).enumerate() {
            row[i] = base + s as f64 * t[0];
        }
    }
    for (row, mass) in posterior.chunks_exact_mut(q).zip(log_mass) {
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.;
        for p in row.iter_mut() {
            *p = (*p - max).exp();
            sum += *p;
        }
        for p in row {
            *p /= sum
        }
        *mass = max + sum.ln();
    }
}

pub(crate) fn score_table(grid: &Grid, steps: &[f64]) -> Vec<f64> {
    let q = grid.nodes.len();
    let mut weights = vec![0.; q * (steps.len() + 1)];
    let mut means = vec![0.; steps.len() + 1];
    tables(grid, steps, &mut weights, &mut means);
    for (row, m) in weights.chunks_exact(q).zip(&mut means) {
        *m = row.iter().zip(&grid.nodes).map(|(w, t)| w * t[0]).sum();
    }
    means
}

fn summarize<const K: usize>(
    x: &[u8],
    totals: &mut [usize],
    hist: &mut [usize],
    raw: &mut [u16],
) -> Result<()> {
    // Up to 255 binary responses fit in each byte lane without carry.
    let mut bad = 0u64;
    let mut bins = [[0usize; 65]; 4];
    for (rows, values) in x.chunks(255 * K).zip(raw.chunks_mut(255)) {
        let mut packed = 0u64;
        for (i, (row, score)) in rows.as_chunks::<K>().0.iter().zip(values).enumerate() {
            let mut bytes = [0u8; 8];
            bytes[..K].copy_from_slice(row);
            let word = u64::from_le_bytes(bytes);
            bad |= word;
            packed = packed.wrapping_add(word);
            let s = word.count_ones();
            bins[i & 3][s as usize] += 1;
            *score = s as u16;
        }
        for (sum, v) in totals.iter_mut().zip(packed.to_le_bytes()) {
            *sum += v as usize;
        }
    }
    if bad & 0xfefefefefefefefe != 0 {
        return Err("expected complete binary responses");
    }
    for lane in bins {
        for (h, v) in hist.iter_mut().zip(lane) {
            *h += v;
        }
    }
    Ok(())
}

/// MML-EM from zero starts. Returns one EAP per person in scores.
/// Covariance is the inverse observed information for fitted steps.
pub fn rasch_fit(
    x: &[u8],
    k: usize,
    grid: &Grid,
    iters: usize,
    tol: f64,
    scores: &mut [f64],
) -> Result<RaschFit> {
    let n = scores.len();
    if grid.d != 1
        || k == 0
        || k > 512
        || n == 0
        || n.checked_mul(k) != Some(x.len())
        || iters == 0
        || !tol.is_finite()
        || tol <= 0.
    {
        return Err("invalid Rasch form, grid or iteration settings");
    }
    let mut raw = vec![0; n];
    let mut totals = vec![0; k];
    let mut hist = vec![0; k + 1];
    match k {
        5 => summarize::<5>(x, &mut totals, &mut hist, &mut raw)?,
        6 => summarize::<6>(x, &mut totals, &mut hist, &mut raw)?,
        7 => summarize::<7>(x, &mut totals, &mut hist, &mut raw)?,
        8 => summarize::<8>(x, &mut totals, &mut hist, &mut raw)?,
        _ => {
            for (row, s) in x.chunks_exact(k).zip(&mut raw) {
                for (v, sum) in row.iter().zip(&mut totals) {
                    if *v > 1 {
                        return Err("expected complete binary responses");
                    }
                    *s += *v as u16;
                    *sum += *v as usize;
                }
                hist[*s as usize] += 1;
            }
        }
    }
    if totals.iter().any(|&v| v == 0 || v == n) {
        return Err("constant item has no finite Rasch step");
    }
    let q = grid.nodes.len();
    let mut steps = vec![0.; k];
    let mut weights = vec![0.; q * (k + 1)];
    let mut mass = vec![0.; k + 1];
    let mut counts = vec![0.; q];
    let exp_neg: Vec<_> = grid.nodes.iter().map(|t| (-t[0]).exp()).collect();
    let mut change = f64::INFINITY;
    let mut iteration = 0;
    loop {
        tables(grid, &steps, &mut weights, &mut mass);
        if change <= tol || iteration == iters {
            break;
        }
        counts.fill(0.);
        for (row, &freq) in weights.chunks_exact(q).zip(&hist) {
            for (c, w) in counts.iter_mut().zip(row) {
                *c += freq as f64 * w;
            }
        }
        change = 0.;
        for (b, &total) in steps.iter_mut().zip(&totals) {
            let old = *b;
            for _ in 0..50 {
                let (mut g, mut h) = (-(total as f64), 0.);
                let odds = b.exp();
                for (t, c) in exp_neg.iter().zip(&counts) {
                    let p = 1. / (1. + odds * t);
                    g += c * p;
                    h += c * p * (1. - p);
                }
                if h <= 0. {
                    return Err("degenerate Rasch information");
                }
                let delta = (g / h).clamp(-2., 2.);
                *b += delta;
                if delta.abs() < 1e-13 {
                    break;
                }
            }
            change = change.max((*b - old).abs());
        }
        iteration += 1;
    }
    let ll = mass
        .iter()
        .zip(&hist)
        .map(|(m, &f)| m * f as f64)
        .sum::<f64>()
        - steps
            .iter()
            .zip(&totals)
            .map(|(b, &f)| b * f as f64)
            .sum::<f64>();
    let mut eap = vec![0.; k + 1];
    let mut posterior_sd = vec![0.; k + 1];
    let mut covariance = vec![0.; k * k];
    let mut probs = vec![0.; k];
    let mut mean = vec![0.; k];
    // Louis identity: expected complete information minus posterior
    // covariance of the complete-data score, once per raw score.
    for (s, row) in weights.chunks_exact(q).enumerate() {
        let freq = hist[s] as f64;
        mean.fill(0.);
        for (t, &w) in grid.nodes.iter().zip(row) {
            eap[s] += w * t[0];
            for i in 0..k {
                let p = logistic(t[0] - steps[i]);
                probs[i] = p;
                mean[i] += w * p;
                covariance[i * k + i] += freq * w * p * (1. - p);
            }
            outer(&mut covariance, &probs, -freq * w);
        }
        outer(&mut covariance, &mean, freq);
        posterior_sd[s] = grid
            .nodes
            .iter()
            .zip(row)
            .map(|(t, w)| w * (t[0] - eap[s]).powi(2))
            .sum::<f64>()
            .sqrt();
    }
    invert(&mut covariance, k)?;
    for (out, s) in scores.iter_mut().zip(raw) {
        *out = eap[s as usize]
    }
    Ok(RaschFit {
        steps,
        eap,
        posterior_sd,
        covariance,
        report: EmReport {
            iterations: iteration,
            log_likelihood: ll,
            converged: change <= tol,
        },
    })
}
