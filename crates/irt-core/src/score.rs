use super::*;
pub struct Grid {
    pub(crate) nodes: Vec<Vec<f64>>,
    pub(crate) logw: Vec<f64>,
    pub(crate) d: usize,
}
impl Grid {
    pub fn new(d: usize, n: usize) -> Result<Self> {
        if !(1..=D).contains(&d)
            || !(2..=100).contains(&n)
            || n.checked_pow(d as u32).is_none_or(|s| s > 1_000_000)
        {
            return Err("invalid quadrature size");
        }
        // Implicit QL on the probabilists' Hermite Jacobi matrix.
        let mut a = vec![0f64; n];
        let mut e: Vec<_> = (1..=n).map(|x| (x as f64).sqrt()).collect();
        e[n - 1] = 0.;
        let mut w = vec![0.; n];
        w[0] = 1.;
        for l in 0..n {
            for it in 0..64 {
                let m = (l..n).find(|&i| e[i].abs() < 1e-15).unwrap();
                if m == l {
                    break;
                }
                if it == 63 {
                    return Err("quadrature eigensolver failed");
                }
                let mut g = (a[l + 1] - a[l]) / (2. * e[l]);
                g = a[m] - a[l] + e[l] / (g + g.hypot(1.).copysign(g));
                let (mut s, mut c, mut p) = (1., 1., 0.);
                for i in (l..m).rev() {
                    let f = s * e[i];
                    let b = c * e[i];
                    let h = f.hypot(g);
                    e[i + 1] = h;
                    s = f / h;
                    c = g / h;
                    g = a[i + 1] - p;
                    let r = (a[i] - g) * s + 2. * c * b;
                    p = s * r;
                    a[i + 1] = g + p;
                    g = c * r - b;
                    let v = w[i + 1];
                    w[i + 1] = s * w[i] + c * v;
                    w[i] = c * w[i] - s * v;
                }
                a[l] -= p;
                e[l] = g;
                e[m] = 0.;
            }
        }
        let mut nodes = Vec::new();
        let mut logw = Vec::new();
        for mut i in 0..n.pow(d as u32) {
            let mut t = Vec::with_capacity(d);
            let mut lw = 0.;
            for _ in 0..d {
                t.push(a[i % n]);
                lw += 2. * w[i % n].abs().ln();
                i /= n
            }
            nodes.push(t);
            logw.push(lw)
        }
        Ok(Self { nodes, logw, d })
    }
    pub fn points(&self) -> impl Iterator<Item = (&[f64], f64)> {
        self.nodes
            .iter()
            .zip(&self.logw)
            .map(|(t, w)| (t.as_slice(), w.exp()))
    }
}
pub struct Posterior<'a> {
    grid: &'a Grid,
    offset: Vec<usize>,
    logs: Vec<f64>,
    work: Vec<f64>,
}
impl<'a> Posterior<'a> {
    pub fn new(bank: &[Item], grid: &'a Grid) -> Result<Self> {
        if validate(bank, &[])? != grid.d {
            return Err("dimension mismatch");
        }
        let mut offset = vec![0];
        for b in bank {
            offset.push(offset.last().unwrap() + b.categories())
        }
        let n = grid.nodes.len();
        let mut logs = vec![0.; n * offset[bank.len()]];
        for (i, b) in bank.iter().enumerate() {
            for (j, t) in grid.nodes.iter().enumerate() {
                let r = b.curve(t);
                for k in 0..b.categories() {
                    logs[(offset[i] + k) * n + j] = b.log_probability(t, &r, k)
                }
            }
        }
        Ok(Self {
            grid,
            offset,
            logs,
            work: vec![0.; n],
        })
    }
    pub(crate) fn update(&mut self, x: &[u8]) -> Result<f64> {
        if x.len() + 1 != self.offset.len() {
            return Err("response length mismatch");
        }
        let n = self.work.len();
        self.work.copy_from_slice(&self.grid.logw);
        for (i, &v) in x.iter().enumerate() {
            if v == NA {
                continue;
            }
            let j = self.offset[i] + v as usize;
            if j >= self.offset[i + 1] {
                return Err("invalid category");
            }
            for (a, b) in self.work.iter_mut().zip(&self.logs[j * n..][..n]) {
                *a += b
            }
        }
        let max = self.work.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.;
        for v in &mut self.work {
            *v = (*v - max).exp();
            sum += *v
        }
        if !sum.is_finite() {
            return Err("zero marginal probability");
        }
        for v in &mut self.work {
            *v /= sum
        }
        Ok(max + sum.ln())
    }
    pub fn eap(&mut self, x: &[u8], out: &mut [f64]) -> Result<f64> {
        if out.len() != self.grid.d {
            return Err("dimension mismatch");
        }
        let ll = self.update(x)?;
        out.fill(0.);
        for (t, w) in self.grid.nodes.iter().zip(&self.work) {
            for (a, b) in out.iter_mut().zip(t) {
                *a += w * b
            }
        }
        Ok(ll)
    }
    /// Posterior mean and row-major covariance, including missing responses.
    pub fn moments(&mut self, x: &[u8], mean: &mut [f64], cov: &mut [f64]) -> Result<f64> {
        let d = self.grid.d;
        if cov.len() != d * d {
            return Err("wrong covariance size");
        }
        let ll = self.eap(x, mean)?;
        cov.fill(0.);
        let mut delta = [0.; D];
        for (node, &w) in self.grid.nodes.iter().zip(&self.work) {
            for i in 0..d {
                delta[i] = node[i] - mean[i]
            }
            outer(cov, &delta[..d], w)
        }
        Ok(ll)
    }
    pub(crate) fn weights(&self) -> &[f64] {
        &self.work
    }
}
impl Curve {
    fn info(&self, k: usize) -> f64 {
        (0..k).map(|j| self.p[j] * self.s[j].powi(2)).sum()
    }
}
pub fn information(bank: &[Item], t: &[f64]) -> Result<Vec<f64>> {
    let d = validate(bank, &[])?;
    if d != t.len() || t.iter().any(|x| !x.is_finite()) {
        return Err("invalid theta");
    }
    let mut m = vec![0.; d * d];
    for b in bank {
        outer(&mut m, &b.a, b.curve(t).info(b.categories()))
    }
    Ok(m)
}
pub fn select(bank: &[Item], t: &[f64], used: &[bool]) -> Result<usize> {
    if validate(bank, &[])? != t.len()
        || used.len() != bank.len()
        || t.iter().any(|x| !x.is_finite())
    {
        return Err("invalid CAT input");
    }
    let mut best = None;
    let mut max = -1.;
    for (i, b) in bank.iter().enumerate() {
        if !used[i] {
            let v = b.curve(t).info(b.categories()) * dot(&b.a, &b.a);
            if v > max {
                max = v;
                best = Some(i)
            }
        }
    }
    best.ok_or("bank exhausted")
}
#[derive(Clone, Copy, PartialEq)]
pub enum Method {
    Map,
    Mle,
    Wle,
}
pub(crate) fn joint(bank: &[Item], x: &[u8], t: &[f64], prior: bool) -> f64 {
    let mut ll = if prior { -0.5 * dot(t, t) } else { 0. };
    for (b, &v) in bank.iter().zip(x) {
        if v != NA {
            ll += b.log_probability(t, &b.curve(t), v as usize)
        }
    }
    ll
}
fn equation(
    bank: &[Item],
    x: &[u8],
    t: &[f64],
    method: Method,
    g: &mut [f64],
    m: &mut [f64],
) -> Result<()> {
    let d = t.len();
    m.fill(0.);
    g.fill(0.);
    if method == Method::Map {
        for i in 0..d {
            m[i * d + i] = 1.;
            g[i] = -t[i]
        }
    }
    for (b, &v) in bank.iter().zip(x) {
        if v == NA {
            continue;
        }
        let r = b.curve(t);
        outer(m, &b.a, r.info(b.categories()));
        for (value, a) in g.iter_mut().zip(&b.a) {
            *value += a * r.s[v as usize]
        }
    }
    invert(m, d)?;
    if method == Method::Wle {
        for (b, &v) in bank.iter().zip(x) {
            if v == NA {
                continue;
            }
            let r = b.curve(t);
            let j: f64 = (0..b.categories())
                .map(|k| r.p[k] * r.s[k] * r.second[k])
                .sum();
            let adj = 0.5 * j * quadratic(m, &b.a);
            for (v, a) in g.iter_mut().zip(&b.a) {
                *v += adj * a
            }
        }
    }
    Ok(())
}
pub fn score(bank: &[Item], x: &[u8], method: Method) -> Result<Vec<f64>> {
    let d = validate(bank, x)?;
    if x.len() != bank.len() {
        return Err("expected one response row");
    }
    if method == Method::Mle
        && (x.iter().all(|&v| v == NA || v == 0)
            || bank
                .iter()
                .zip(x)
                .all(|(b, &v)| v == NA || v as usize + 1 == b.categories()))
        && bank.iter().all(|b| b.a.iter().all(|&v| v >= 0.))
    {
        return Err("unbounded MLE");
    }
    let mut t = vec![0.; d];
    let mut trial = vec![0.; d];
    let mut g = vec![0.; d];
    let mut m = vec![0.; d * d];
    let mut next = g.clone();
    let mut inv = m.clone();
    for _ in 0..150 {
        equation(bank, x, &t, method, &mut g, &mut m)?;
        let mut step = [0.; D];
        let mut scale = 1f64;
        for i in 0..d {
            step[i] = dot(&m[i * d..][..d], &g);
            scale = scale.max(step[i].abs())
        }
        if dot(&step, &step) < 1e-16 {
            return Ok(t);
        }
        let prior = method == Method::Map;
        let ll = joint(bank, x, &t, prior);
        loop {
            for i in 0..d {
                trial[i] = t[i] + step[i] / scale
            }
            let ok = if method == Method::Wle {
                equation(bank, x, &trial, method, &mut next, &mut inv).is_ok()
                    && dot(&next, &next) < dot(&g, &g)
            } else {
                joint(bank, x, &trial, prior) >= ll - 1e-12
            };
            if ok {
                t.copy_from_slice(&trial);
                break;
            }
            scale *= 2.;
            if scale > 1e10 {
                return Err("score line search failed");
            }
        }
    }
    Err("score did not converge")
}

/// Scalar EAP with cached probability products and a log-domain fallback.
pub struct ScalarEap<'a> {
    post: Posterior<'a>,
    blocks: Vec<(usize, Vec<f64>)>,
    binary: bool,
    by_total: Option<Vec<f64>>,
    theta: Vec<f64>,
}
impl<'a> ScalarEap<'a> {
    pub fn new(bank: &[Item], grid: &'a Grid) -> Result<Self> {
        if grid.d != 1 {
            return Err("expected a scalar grid");
        }
        let post = Posterior::new(bank, grid)?;
        let (theta, w): (Vec<_>, Vec<_>) = grid.points().map(|(t, w)| (t[0], w)).unzip();
        // Bound the joint response table for each consecutive item block.
        let n = w.len();
        let mut blocks = Vec::new();
        let mut start = 0;
        while start < bank.len() {
            let mut end = start;
            let mut size = 1;
            while end < bank.len() && size * bank[end].categories() <= 32 {
                size *= bank[end].categories();
                end += 1;
            }
            let mut table = vec![1.; size * n];
            for (mut index, probs) in table.chunks_exact_mut(n).enumerate() {
                if start == 0 {
                    probs.copy_from_slice(&w)
                }
                for i in (start..end).rev() {
                    let k = bank[i].categories();
                    let j = post.offset[i] + index % k;
                    index /= k;
                    for (p, l) in probs.iter_mut().zip(&post.logs[j * n..][..n]) {
                        *p *= l.exp()
                    }
                }
            }
            blocks.push((end, table));
            start = end;
        }
        Ok(Self {
            post,
            blocks,
            by_total: (bank.len() <= 512 && bank.iter().all(|b| b.model == Rasch && b.a[0] == 1.))
                .then(|| {
                    rasch::score_table(grid, &bank.iter().map(|b| b.steps[0]).collect::<Vec<_>>())
                }),
            binary: bank.iter().all(|b| b.categories() == 2),
            theta,
        })
    }
    /// Score a row-major matrix into caller-owned storage.
    pub fn batch(&mut self, x: &[u8], out: &mut [f64]) -> Result<()> {
        let k = self.post.offset.len() - 1;
        if out.len().checked_mul(k) != Some(x.len()) {
            return Err("wrong output length");
        }
        if let Some(table) = &self.by_total {
            for (row, v) in x.chunks_exact(k).zip(out) {
                let mut sum = 0usize;
                let mut check = 0;
                for &r in row {
                    sum += r as usize;
                    check |= r;
                }
                if check > 1 {
                    self.post.eap(row, std::slice::from_mut(v))?;
                } else {
                    *v = table[sum];
                }
            }
            return Ok(());
        }
        if self.binary && self.blocks.len() == 1 {
            match self.theta.len() {
                16 => return self.binary_batch::<16>(x, out),
                32 => return self.binary_batch::<32>(x, out),
                64 => return self.binary_batch::<64>(x, out),
                _ => (),
            }
        }
        for (row, v) in x.chunks_exact(k).zip(out) {
            *v = self.estimate(row)?
        }
        Ok(())
    }
    fn binary_batch<const Q: usize>(&mut self, x: &[u8], out: &mut [f64]) -> Result<()> {
        match self.blocks[0].0 {
            1 => self.binary_rows::<Q, 1>(x, out),
            2 => self.binary_rows::<Q, 2>(x, out),
            3 => self.binary_rows::<Q, 3>(x, out),
            4 => self.binary_rows::<Q, 4>(x, out),
            5 => self.binary_rows::<Q, 5>(x, out),
            _ => unreachable!(),
        }
    }
    fn binary_rows<const Q: usize, const WIDTH: usize>(
        &mut self,
        x: &[u8],
        out: &mut [f64],
    ) -> Result<()> {
        let table = &self.blocks[0].1;
        let nodes: &[f64; Q] = self.theta.as_slice().try_into().unwrap();
        let masses = table.as_chunks::<Q>().0;
        for (row, v) in x.as_chunks::<WIDTH>().0.iter().zip(out) {
            let mut index = 0;
            let mut check = 0;
            for &r in row {
                check |= r;
                index = (index << 1) + r as usize
            }
            if check > 1 {
                let mut tmp = [0.];
                self.post.eap(row, &mut tmp)?;
                *v = tmp[0];
                continue;
            }
            let weights = &masses[index];
            let mut s = [0.; 8];
            let mut m = [0.; 8];
            for (a, t) in weights
                .as_chunks::<8>()
                .0
                .iter()
                .zip(nodes.as_chunks::<8>().0)
            {
                for i in 0..8 {
                    s[i] += a[i];
                    m[i] += a[i] * t[i]
                }
            }
            let reduce =
                |x: [f64; 8]| ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]));
            let total = reduce(s);
            if total < 1e-280 {
                let mut tmp = [0.];
                self.post.eap(row, &mut tmp)?;
                *v = tmp[0]
            } else {
                *v = reduce(m) / total
            }
        }
        Ok(())
    }
    pub fn estimate(&mut self, row: &[u8]) -> Result<f64> {
        let n = self.theta.len();
        if row.len() + 1 != self.post.offset.len() {
            return Err("wrong row width");
        }
        let mut start = 0;
        let mut last = &[][..];
        for (end, table) in &self.blocks {
            let mut index = 0;
            if self.binary {
                for &x in &row[start..*end] {
                    if x > 1 {
                        let mut out = [0.];
                        self.post.eap(row, &mut out)?;
                        return Ok(out[0]);
                    }
                    index = (index << 1) + x as usize;
                }
            } else {
                for (&x, pair) in row[start..*end]
                    .iter()
                    .zip(self.post.offset[start..=*end].windows(2))
                {
                    if x == NA {
                        let mut out = [0.];
                        self.post.eap(row, &mut out)?;
                        return Ok(out[0]);
                    }
                    let k = pair[1] - pair[0];
                    if x as usize >= k {
                        return Err("invalid category");
                    }
                    index = index * k + x as usize;
                }
            }
            last = &table[index * n..][..n];
            if start > 0 {
                for (x, p) in self.post.work.iter_mut().zip(last) {
                    *x *= p
                }
            } else if *end < row.len() {
                self.post.work.copy_from_slice(last)
            }
            start = *end;
        }
        let base = if self.blocks.len() == 1 {
            last
        } else {
            &self.post.work
        };
        let mut s = [0.; 8];
        let mut m = [0.; 8];
        let (a, ar) = base.as_chunks::<8>();
        let (c, cr) = self.theta.as_chunks::<8>();
        for (u, t) in a.iter().zip(c) {
            for i in 0..8 {
                let z = u[i];
                s[i] += z;
                m[i] += z * t[i]
            }
        }
        let reduce =
            |x: [f64; 8]| ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]));
        let mut total = reduce(s);
        let mut num = reduce(m);
        for (&z, t) in ar.iter().zip(cr) {
            total += z;
            num += z * t
        }
        if total < 1e-280 {
            let mut out = [0.];
            self.post.eap(row, &mut out)?;
            return Ok(out[0]);
        }
        Ok(num / total)
    }
}
