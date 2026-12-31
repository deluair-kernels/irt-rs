//! Logistic scale IRT with a standard normal latent distribution.
mod fit;
mod inference;
pub use inference::*;
mod rasch;
pub use rasch::*;
mod score;
mod stats;
pub use fit::*;
pub use score::*;
pub use stats::*;

pub type Result<T> = std::result::Result<T, &'static str>;
pub const NA: u8 = 255;
const D: usize = 8;
const K: usize = 32;
const N: usize = D + K;
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Model {
    Rasch,
    Two,
    Three,
    Grm,
    Gpcm,
}
use Model::*;
#[derive(Clone, Debug)]
pub struct Item {
    pub model: Model,
    pub a: Vec<f64>,
    pub steps: Vec<f64>,
    pub c: f64,
}
fn logistic(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
#[derive(Default)]
struct Curve {
    p: [f64; K],
    s: [f64; K],
    second: [f64; K],
    cum: [f64; K],
}
impl Item {
    pub fn categories(&self) -> usize {
        self.steps.len() + 1
    }
    pub fn validate(&self, d: usize) -> Result<()> {
        if !(1..=D).contains(&d)
            || self.a.len() != d
            || !(2..=K).contains(&self.categories())
            || self.a.iter().chain(&self.steps).any(|v| !v.is_finite())
            || !(0.0..1.).contains(&self.c)
            || (self.model != Three && self.c != 0.)
            || (matches!(self.model, Rasch | Two | Three) && self.categories() != 2)
            || (self.model == Grm && self.steps.windows(2).any(|w| w[0] >= w[1]))
            || (self.model == Rasch && (dot(&self.a, &self.a) - 1.).abs() > 1e-12)
        {
            return Err("invalid item parameters");
        }
        Ok(())
    }
    // s = d log(p)/d eta, second = p''/p.
    fn curve(&self, t: &[f64]) -> Curve {
        let mut r = Curve::default();
        let z = dot(&self.a, t);
        let k = self.categories();
        match self.model {
            Rasch | Two | Three => {
                let x = z - self.steps[0];
                let l = logistic(x);
                let q = logistic(-x);
                r.p[0] = (1. - self.c) * q;
                r.p[1] = self.c + (1. - self.c) * l;
                r.s[0] = -l;
                r.s[1] = if self.c == 0. { q } else { r.p[0] * l / r.p[1] };
                for j in 0..2 {
                    r.second[j] = r.s[j] * (q - l)
                }
                r.cum[1] = l;
            }
            Grm => {
                r.cum[0] = 1.;
                for (i, b) in self.steps.iter().enumerate() {
                    r.cum[i + 1] = logistic(z - b)
                }
                for j in 0..k {
                    let lo = r.cum[j];
                    let hi = if j + 1 < k { r.cum[j + 1] } else { 0. };
                    let complement = if j + 1 < k {
                        logistic(self.steps[j] - z)
                    } else {
                        1.
                    };
                    let gap = if j == 0 || j + 1 == k {
                        1.
                    } else {
                        -(self.steps[j - 1] - self.steps[j]).exp_m1()
                    };
                    r.p[j] = lo * complement * gap;
                    r.s[j] = 1. - lo - hi;
                    r.second[j] = r.s[j].powi(2) - lo * (1. - lo) - hi * (1. - hi)
                }
            }
            Gpcm => {
                let mut max = 0f64;
                for j in 1..k {
                    r.p[j] = r.p[j - 1] + z - self.steps[j - 1];
                    max = max.max(r.p[j])
                }
                let mut sum = 0.;
                for v in &mut r.p[..k] {
                    *v = (*v - max).exp();
                    sum += *v
                }
                let (mut mean, mut var) = (0., 0.);
                for j in (0..k).rev() {
                    r.p[j] /= sum;
                    mean += j as f64 * r.p[j];
                    r.cum[j] = r.p[j] + if j + 1 < k { r.cum[j + 1] } else { 0. }
                }
                for j in 0..k {
                    r.s[j] = j as f64 - mean;
                    var += r.p[j] * r.s[j].powi(2)
                }
                for j in 0..k {
                    r.second[j] = r.s[j].powi(2) - var
                }
            }
        }
        r
    }
    // Preserve log likelihood when a category mass underflows in the tails.
    fn log_probability(&self, t: &[f64], r: &Curve, j: usize) -> f64 {
        if r.p[j] >= f64::MIN_POSITIVE {
            return r.p[j].ln();
        }
        let z = dot(&self.a, t);
        let log_sigmoid = |x: f64| x.min(0.) - (-x.abs()).exp().ln_1p();
        match self.model {
            Rasch | Two | Three if j == 0 => (-self.c).ln_1p() + log_sigmoid(self.steps[0] - z),
            Rasch | Two | Three => {
                let a = self.c.ln();
                let b = (-self.c).ln_1p() + log_sigmoid(z - self.steps[0]);
                a.max(b) + (-(a - b).abs()).exp().ln_1p()
            }
            Grm if j == 0 => log_sigmoid(self.steps[0] - z),
            Grm if j == self.steps.len() => log_sigmoid(z - self.steps[j - 1]),
            Grm => {
                log_sigmoid(z - self.steps[j - 1])
                    + log_sigmoid(self.steps[j] - z)
                    + (-(self.steps[j - 1] - self.steps[j]).exp_m1()).ln()
            }
            Gpcm => {
                let mut logits = [0.; K];
                let mut top = 0f64;
                for (i, b) in self.steps.iter().enumerate() {
                    logits[i + 1] = logits[i] + z - b;
                    top = top.max(logits[i + 1]);
                }
                (logits[j] - top)
                    - logits[..self.categories()]
                        .iter()
                        .map(|x| (x - top).exp())
                        .sum::<f64>()
                        .ln()
            }
        }
    }
    pub fn probabilities(&self, t: &[f64]) -> Result<Vec<f64>> {
        self.validate(t.len())?;
        if t.iter().any(|v| !v.is_finite()) {
            return Err("invalid theta");
        }
        let p = self.curve(t).p[..self.categories()].to_vec();
        if !p.iter().sum::<f64>().is_finite() {
            return Err("invalid probabilities");
        }
        Ok(p)
    }
}
fn validate(bank: &[Item], x: &[u8]) -> Result<usize> {
    let d = bank.first().ok_or("empty bank")?.a.len();
    for b in bank {
        b.validate(d)?
    }
    if !x.len().is_multiple_of(bank.len())
        || x.iter()
            .enumerate()
            .any(|(i, &v)| v != NA && v as usize >= bank[i % bank.len()].categories())
    {
        return Err("invalid response matrix");
    }
    Ok(d)
}
fn invert(m: &mut [f64], n: usize) -> Result<()> {
    // Symmetric positive definite sweep.
    for k in 0..n {
        let v = m[k * n + k];
        if !v.is_finite() || v <= 1e-13 {
            return Err("singular information");
        }
        for i in 0..n {
            if i != k {
                let h = m[i * n + k] / v;
                for j in 0..n {
                    if j != k {
                        m[i * n + j] -= h * m[k * n + j]
                    }
                }
            }
        }
        for i in 0..n {
            if i != k {
                m[i * n + k] /= -v;
                m[k * n + i] /= v
            }
        }
        m[k * n + k] = 1. / v
    }
    Ok(())
}
fn outer(m: &mut [f64], a: &[f64], w: f64) {
    for (row, x) in m.chunks_exact_mut(a.len()).zip(a) {
        for (v, y) in row.iter_mut().zip(a) {
            *v += w * x * y
        }
    }
}
fn quadratic(m: &[f64], a: &[f64]) -> f64 {
    m.chunks_exact(a.len())
        .zip(a)
        .map(|(row, x)| dot(row, a) * x)
        .sum()
}
