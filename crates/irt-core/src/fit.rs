use super::*;

struct Block {
    g: Vec<f64>,
    h: Vec<f64>,
}
impl Item {
    pub fn free_parameters(&self) -> usize {
        self.steps.len()
            + if self.model == Rasch {
                0
            } else {
                self.a.iter().filter(|&&a| a != 0.).count()
            }
            + usize::from(self.model == Three)
    }
    fn gradient(&self, r: &Curve, t: &[f64], j: usize, g: &mut [f64]) {
        let mut i = 0;
        if self.model != Rasch {
            for (&a, &x) in self.a.iter().zip(t) {
                if a != 0. {
                    g[i] = x * r.s[j];
                    i += 1
                }
            }
        }
        match self.model {
            Rasch | Two | Three => {
                g[i] = -r.s[j];
                if self.model == Three {
                    g[i + 1] = if j == 0 {
                        -1. / (1. - self.c)
                    } else {
                        (1. - r.cum[1]) / r.p[1]
                    }
                }
            }
            Gpcm => {
                for k in 1..self.categories() {
                    g[i + k - 1] = r.cum[k] - f64::from(j >= k)
                }
            }
            Grm => {
                g[i..].fill(0.);
                let gap_term = if j > 0 && j < self.steps.len() {
                    (self.steps[j] - self.steps[j - 1]).exp_m1().recip()
                } else {
                    0.
                };
                if j > 0 {
                    g[i + j - 1] = r.cum[j] - 1. - gap_term
                }
                if j < self.steps.len() {
                    g[i + j] = r.cum[j + 1] + gap_term
                }
            }
        }
    }
    fn moved(&self, step: &[f64], gain: f64) -> Self {
        let mut b = self.clone();
        let mut i = 0;
        if self.model != Rasch {
            for a in &mut b.a {
                if *a != 0. {
                    *a += gain * step[i];
                    if *a == 0. {
                        *a = 1e-10
                    }
                    i += 1
                }
            }
        }
        for x in &mut b.steps {
            *x += gain * step[i];
            i += 1
        }
        if self.model == Three {
            b.c = (b.c + gain * step[i]).clamp(0., 1. - 1e-8)
        }
        b
    }
}
impl Block {
    fn new(b: &Item) -> Self {
        let n = b.free_parameters();
        Self {
            g: vec![0.; n],
            h: vec![0.; n * n],
        }
    }
    fn clear(&mut self) {
        self.g.fill(0.);
        self.h.fill(0.)
    }
    fn add(&mut self, b: &Item, t: &[f64], counts: &[f64]) -> f64 {
        let total = counts.iter().sum::<f64>();
        if total == 0. {
            return 0.;
        }
        let r = b.curve(t);
        let mut tmp = [0.; N];
        let u = &mut tmp[..self.g.len()];
        let mut ll = 0.;
        for (j, &v) in counts.iter().enumerate() {
            if r.p[j] == 0. {
                if v > 0. {
                    return f64::NEG_INFINITY;
                }
                continue;
            }
            b.gradient(&r, t, j, u);
            if v > 0. {
                ll += v * r.p[j].ln();
                for (a, x) in self.g.iter_mut().zip(u.iter()) {
                    *a += v * x
                }
            }
            outer(&mut self.h, u, total * r.p[j])
        }
        ll
    }
    fn direction(&mut self) -> Result<[f64; N]> {
        let n = self.g.len();
        for i in 0..n {
            self.h[i * n + i] += 1e-7
        }
        invert(&mut self.h, n)?;
        let mut step = [0.; N];
        for (dst, row) in step.iter_mut().zip(self.h.chunks_exact(n)) {
            *dst = dot(row, &self.g);
        }
        let scale = step.iter().map(|x| x.abs()).fold(1., f64::max);
        for x in &mut step {
            *x /= scale
        }
        Ok(step)
    }
}
#[derive(Debug)]
pub struct EmReport {
    pub iterations: usize,
    pub log_likelihood: f64,
    pub converged: bool,
}
fn check(bank: &[Item], x: &[u8], iters: usize) -> Result<usize> {
    let d = validate(bank, x)?;
    if iters == 0 {
        return Err("positive iteration limit required");
    }
    for (i, b) in bank.iter().enumerate() {
        if dot(&b.a, &b.a) == 0. {
            return Err("need nonzero slopes");
        }
        let mut observed = x
            .iter()
            .skip(i)
            .step_by(bank.len())
            .copied()
            .filter(|&v| v != NA);
        let first = observed.next().ok_or("unobserved item")?;
        if observed.all(|v| v == first) {
            return Err("constant item has no finite calibration");
        }
    }
    Ok(d)
}
pub fn em(bank: &mut [Item], x: &[u8], grid: &Grid, iters: usize, tol: f64) -> Result<EmReport> {
    if check(bank, x, iters)? != grid.d {
        return Err("dimension mismatch");
    }
    // Equal patterns have identical node posteriors throughout calibration.
    let mut rows: Vec<_> = x.chunks_exact(bank.len()).collect();
    rows.sort_unstable();
    let mut patterns = Vec::new();
    for group in rows.chunk_by(|a, b| a == b) {
        patterns.push((group[0], group.len() as f64))
    }
    drop(rows);
    if !tol.is_finite() || tol <= 0. {
        return Err("invalid tolerance");
    }
    let mut counts: Vec<_> = bank
        .iter()
        .map(|b| vec![0.; grid.nodes.len() * b.categories()])
        .collect();
    let mut prev = f64::NEG_INFINITY;
    for it in 0..=iters {
        let mut post = Posterior::new(bank, grid)?;
        for c in &mut counts {
            c.fill(0.)
        }
        let mut ll = 0.;
        for &(row, frequency) in &patterns {
            ll += frequency * post.update(row)?;
            for ((&v, b), c) in row.iter().zip(bank.iter()).zip(&mut counts) {
                if v != NA {
                    for (p, w) in c.chunks_exact_mut(b.categories()).zip(post.weights()) {
                        p[v as usize] += frequency * w
                    }
                }
            }
        }
        if ll < prev - 1e-7 * (1. + prev.abs()) {
            return Err("EM likelihood decreased");
        }
        let converged = (ll - prev).abs() <= tol;
        if it == iters || converged {
            return Ok(EmReport {
                iterations: it,
                log_likelihood: ll,
                converged,
            });
        }
        prev = ll;
        for (b, c) in bank.iter_mut().zip(&counts) {
            let k = b.categories();
            let mut block = Block::new(b);
            for _ in 0..12 {
                block.clear();
                let old: f64 = grid
                    .nodes
                    .iter()
                    .zip(c.chunks_exact(k))
                    .map(|(t, u)| block.add(b, t, u))
                    .sum();
                if !old.is_finite() {
                    return Err("degenerate EM likelihood");
                }
                let step = block.direction()?;
                if dot(&step, &step) < 1e-16 {
                    break;
                }
                let mut gain = 1.;
                loop {
                    let candidate = b.moved(&step, gain);
                    if candidate.validate(b.a.len()).is_ok() {
                        let mut obj = 0.;
                        for (t, u) in grid.nodes.iter().zip(c.chunks_exact(k)) {
                            let r = candidate.curve(t);
                            for (p, &v) in r.p.iter().zip(u) {
                                if v > 0. {
                                    obj += v * p.ln()
                                }
                            }
                        }
                        if obj >= old {
                            *b = candidate;
                            break;
                        }
                    }
                    gain *= 0.5;
                    if gain < 1e-8 {
                        break;
                    }
                }
                if gain < 1e-8 {
                    break;
                }
            }
        }
    }
    unreachable!()
}

pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    pub(crate) fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}
pub struct MhConfig {
    pub burn: usize,
    pub iterations: usize,
    pub sweeps: usize,
    pub proposal: f64,
    pub seed: u64,
}
pub fn mhrm(bank: &mut [Item], x: &[u8], cfg: MhConfig) -> Result<f64> {
    let d = check(bank, x, cfg.iterations)?;
    if cfg.sweeps == 0 || !cfg.proposal.is_finite() || cfg.proposal <= 0. {
        return Err("invalid sampler settings");
    }
    let mut rng = Rng(cfg.seed);
    let mut states = vec![0.; d * (x.len() / bank.len())];
    let mut blocks: Vec<_> = bank.iter().map(Block::new).collect();
    let mut avg: Vec<_> = blocks.iter().map(|b| b.h.clone()).collect();
    let (mut accepted, mut proposals) = (0usize, 0usize);
    for it in 0..cfg
        .burn
        .checked_add(cfg.iterations)
        .ok_or("iteration overflow")?
    {
        for block in &mut blocks {
            block.clear()
        }
        for (t, row) in states.chunks_exact_mut(d).zip(x.chunks_exact(bank.len())) {
            let mut old = joint(bank, row, t, true);
            let mut tmp = [0.; D];
            let trial = &mut tmp[..d];
            for _ in 0..cfg.sweeps {
                for j in 0..d {
                    trial[j] = t[j] + cfg.proposal * rng.normal()
                }
                let new = joint(bank, row, trial, true);
                proposals += 1;
                if rng.uniform().ln() < new - old {
                    t.copy_from_slice(trial);
                    old = new;
                    accepted += 1
                }
            }
            if it < cfg.burn {
                continue;
            }
            let mut one = [0.; K];
            for ((b, &v), block) in bank.iter().zip(row).zip(&mut blocks) {
                if v != NA {
                    one[v as usize] = 1.;
                    if !block.add(b, t, &one[..b.categories()]).is_finite() {
                        return Err("degenerate MH likelihood");
                    }
                    one[v as usize] = 0.
                }
            }
        }
        if it < cfg.burn {
            continue;
        }
        let gain = (1. + (it - cfg.burn) as f64 / 10.).powf(-0.7);
        for ((b, block), h) in bank.iter_mut().zip(&mut blocks).zip(&mut avg) {
            for (a, v) in h.iter_mut().zip(&mut block.h) {
                *a += gain * (*v - *a);
                *v = *a
            }
            let step = block.direction()?;
            let mut rate = gain;
            loop {
                let candidate = b.moved(&step, rate);
                if candidate.validate(d).is_ok() {
                    *b = candidate;
                    break;
                }
                rate *= 0.5;
                if rate < 1e-12 {
                    return Err("MH update failed");
                }
            }
        }
    }
    Ok(accepted as f64 / proposals as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn models() -> Vec<Item> {
        [Rasch, Two, Three, Grm, Gpcm]
            .iter()
            .map(|&model| Item {
                model,
                a: if model == Rasch {
                    vec![1., 0.]
                } else {
                    vec![0.8, -0.5]
                },
                steps: if matches!(model, Grm | Gpcm) {
                    vec![-1., 0.2, 1.]
                } else {
                    vec![0.2]
                },
                c: if model == Three { 0.18 } else { 0. },
            })
            .collect()
    }
    #[test]
    fn analytic_scores_match_central_differences() {
        let t = [0.3, -0.4];
        let eps = 1e-5;
        for b in models() {
            let r = b.curve(&t);
            let n = b.free_parameters();
            assert!((r.p.iter().sum::<f64>() - 1.).abs() < 1e-14);
            for j in 0..b.categories() {
                let mut g = vec![0.; n];
                b.gradient(&r, &t, j, &mut g);
                for i in 0..n {
                    let mut unit = vec![0.; n];
                    unit[i] = 1.;
                    let plus = b.moved(&unit, eps).curve(&t).p[j];
                    let minus = b.moved(&unit, -eps).curve(&t).p[j];
                    assert!(((plus.ln() - minus.ln()) / (2. * eps) - g[i]).abs() < 1e-8)
                }
                let delta = 1e-4;
                let p = |h: f64| b.curve(&[t[0] + h / b.a[0], t[1]]).p[j];
                assert!(
                    ((p(delta) - 2. * p(0.) + p(-delta)) / delta.powi(2) - r.second[j] * r.p[j])
                        .abs()
                        < 1e-6
                );
            }
        }
    }
    #[test]
    fn quadrature_moments() {
        for n in [3, 10, 21, 64, 100] {
            let grid = Grid::new(2, n).unwrap();
            for (power, moment) in [(0, 1.), (1, 0.), (2, 1.), (4, 3.)] {
                let v: f64 = grid
                    .points()
                    .map(|(t, w)| w * t[0].powi(power) * t[1].powi(2))
                    .sum();
                assert!((v - moment).abs() < 1e-12)
            }
        }
        assert!(Grid::new(8, 21).is_err());
    }
    #[test]
    fn information_and_cat() {
        let bank = models();
        let t = [0.2, 0.3];
        let info = information(&bank, &t).unwrap();
        assert_eq!(info[1], info[2]);
        let mut sum = [0.; 4];
        let mut trace = vec![];
        for b in &bank {
            let m = information(std::slice::from_ref(b), &t).unwrap();
            trace.push(m[0] + m[3]);
            for (v, x) in sum.iter_mut().zip(m) {
                *v += x
            }
        }
        assert_eq!(&sum[..], info);
        let mut used = vec![false; bank.len()];
        for _ in &bank {
            let best = select(&bank, &t, &used).unwrap();
            assert_eq!(trace[best], trace.iter().copied().fold(0., f64::max));
            trace[best] = 0.;
            used[best] = true
        }
        assert!(select(&bank, &t, &used).is_err())
    }
    #[test]
    fn cached_and_log_domain_agree() {
        let grid = Grid::new(1, 31).unwrap();
        let mut bank = models();
        for b in &mut bank {
            b.a.truncate(1)
        }
        let bank: Vec<_> = bank.iter().cycle().take(15).cloned().collect();
        let mut post = Posterior::new(&bank, &grid).unwrap();
        let mut cache = ScalarEap::new(&bank, &grid).unwrap();
        for x in [0, 1, NA] {
            let row = vec![x; bank.len()];
            let mut out = [0.];
            post.eap(&row, &mut out).unwrap();
            assert!((out[0] - cache.estimate(&row).unwrap()).abs() < 1e-13)
        }
        assert!(cache.estimate(&[2; 15]).is_err());
    }
    #[test]
    fn lord_uses_full_covariance() {
        let c = [1., 0.5, 0.5, 1.];
        let test = lord(&[1., 2.], &[0., 0.], &c, &c).unwrap();
        assert!((test.statistic - 2.).abs() < 1e-14);
        assert_eq!(test.df, 2);
        assert!(lord(&[1.], &[1.], &[0.], &[0.]).is_err())
    }
}
