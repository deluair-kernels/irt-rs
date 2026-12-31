use irt_core::*;
use std::{env, error::Error, fs};
type Output<T> = std::result::Result<T, Box<dyn Error>>;
fn numbers(x: &str) -> Output<Vec<f64>> {
    Ok(x.split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?)
}
fn csv(x: &[f64]) -> String {
    x.iter().map(f64::to_string).collect::<Vec<_>>().join(",")
}
fn main() -> Output<()> {
    let mut a: Vec<_> = env::args().collect();
    let columns = if let Some(i) = a.iter().position(|x| x == "--columns") {
        if i + 2 != a.len() {
            return Err("put --columns names last".into());
        }
        let names = a.pop();
        a.pop();
        names
    } else {
        None
    };
    if a.len() < 4 {
        return Err("usage: irt eap|map|mle|wle|em|mhrm BANK RESPONSES [order] [iterations] OR irt info BANK THETA".into());
    }
    if a[1] == "rasch" {
        let k: usize = a[2].parse()?;
        if !(1..=512).contains(&k) {
            return Err("expected 1 to 512 items".into());
        }
        let x = irt_cli::responses(&a[3], k, columns.as_deref())?;
        let mut scores = vec![0.; x.len() / k];
        let fit = rasch_fit(
            &x,
            k,
            &Grid::new(1, a.get(4).map_or(Ok(32), |x| x.parse())?)?,
            500,
            1e-12,
            &mut scores,
        )?;
        if !fit.report.converged {
            return Err("Rasch EM did not converge".into());
        }
        println!(
            "{}",
            serde_json::json!({"steps":fit.steps,"covariance":fit.covariance,"eap_by_total":fit.eap,"sd_by_total":fit.posterior_sd,"log_likelihood":fit.report.log_likelihood,"iterations":fit.report.iterations})
        );
        return Ok(());
    }
    if a[1] == "dif" {
        let mut y = vec![];
        let mut group = vec![];
        let mut matching = vec![];
        let mut ids = vec![];
        let method = a.get(4).map(String::as_str);
        let clustered = matches!(method, Some("crv1" | "crv2" | "crv3"));
        let mut strata = vec![];
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(false)
            .trim(csv::Trim::All)
            .from_path(&a[3])?;
        for row in reader.records() {
            let row = row?;
            if row.len() != 3 + usize::from(clustered) {
                return Err("expected response,group,matching[,cluster]".into());
            }
            y.push(row[0].parse()?);
            group.push(row[1].parse()?);
            if a[2] == "mh" {
                strata.push(row[2].parse()?)
            } else {
                matching.push(row[2].parse()?)
            }
            if clustered {
                ids.push(row[3].parse()?)
            }
        }
        match a[2].as_str() {
            "mh" if method.is_none() => {
                let result = mantel_haenszel(&y, &group, &strata)?;
                println!("{},{}", result.odds_ratio, result.test.statistic)
            }
            "logistic" if method.is_none() => {
                let result = logistic_dif(&y, &group, &matching)?;
                println!(
                    "{},{},{}",
                    result.uniform.statistic, result.interaction.statistic, result.joint.statistic
                )
            }
            "logistic" => {
                use DifVariance::*;
                let arg = || -> Output<usize> {
                    Ok(a.get(5).ok_or("missing lag or replicate count")?.parse()?)
                };
                let var = match method.unwrap() {
                    "model" => Model,
                    "hc0" => HC0,
                    "hc1" => HC1,
                    "hc2" => HC2,
                    "hc3" => HC3,
                    "crv1" => CRV1(&ids),
                    "crv2" => CRV2(&ids),
                    "crv3" => CRV3(&ids),
                    "hac" => Bartlett(arg()?),
                    "bootstrap" => Bootstrap {
                        replicates: arg()?,
                        seed: 1,
                    },
                    _ => return Err("unknown variance estimator".into()),
                };
                let (fit, cov) = logistic_inference(&y, &group, &matching, var)?;
                let se: Vec<_> = (0..4).map(|i| cov[5 * i].sqrt()).collect();
                println!(
                    "{}",
                    serde_json::json!({"coefficients":fit.coefficients,"se":se,"covariance":cov})
                );
            }
            _ => return Err("expected mh or logistic".into()),
        }
        return Ok(());
    }
    let mut bank = Vec::new();
    for line in fs::read_to_string(&a[2])?.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        if f.len() != 4 {
            return Err("expected model slopes steps guessing".into());
        }
        let model = match f[0] {
            "rasch" => Model::Rasch,
            "2pl" => Model::Two,
            "3pl" => Model::Three,
            "grm" => Model::Grm,
            "gpcm" => Model::Gpcm,
            _ => return Err("unknown model".into()),
        };
        bank.push(Item {
            model,
            a: numbers(f[1])?,
            steps: numbers(f[2])?,
            c: f[3].parse()?,
        })
    }
    let d = bank.first().ok_or("empty bank")?.a.len();
    let op = a[1].as_str();
    if op == "info" {
        println!("{}", csv(&information(&bank, &numbers(&a[3])?)?));
        return Ok(());
    }
    let x = irt_cli::responses(&a[3], bank.len(), columns.as_deref())?;
    let order = a.get(4).map_or(Ok(21), |v| v.parse())?;
    let iters = a.get(5).map_or(Ok(500), |v| v.parse())?;
    match op {
        "sx2" => {
            let grid = Grid::new(d, order)?;
            for i in 0..bank.len() {
                let fit = sx2(&bank, &x, i, &grid, 1.)?;
                println!(
                    "{},{},{},{}",
                    fit.test.statistic, fit.test.df, fit.retained_rows, fit.excluded_rows
                )
            }
        }
        "em" | "mhrm" => {
            if op == "em" {
                let report = em(&mut bank, &x, &Grid::new(d, order)?, iters, 1e-7)?;
                eprintln!("{report:?}");
            } else {
                let rate = mhrm(
                    &mut bank,
                    &x,
                    MhConfig {
                        burn: 50,
                        iterations: iters,
                        sweeps: 4,
                        proposal: 0.6,
                        seed: 1,
                    },
                )?;
                eprintln!("acceptance={rate}")
            }
            for b in bank {
                let name = match b.model {
                    Model::Rasch => "rasch",
                    Model::Two => "2pl",
                    Model::Three => "3pl",
                    Model::Grm => "grm",
                    Model::Gpcm => "gpcm",
                };
                println!("{name} {} {} {}", csv(&b.a), csv(&b.steps), b.c)
            }
        }
        "eap" => {
            let grid = Grid::new(d, order)?;
            if d == 1 {
                let mut scores = vec![0.; x.len() / bank.len()];
                ScalarEap::new(&bank, &grid)?.batch(&x, &mut scores)?;
                for value in scores {
                    println!("{value}")
                }
                return Ok(());
            }
            let mut post = Posterior::new(&bank, &grid)?;
            let mut out = vec![0.; d];
            for row in x.chunks_exact(bank.len()) {
                post.eap(row, &mut out)?;
                println!("{}", csv(&out))
            }
        }
        _ => {
            let method = match op {
                "map" => Method::Map,
                "mle" => Method::Mle,
                "wle" => Method::Wle,
                _ => return Err("unknown command".into()),
            };
            for row in x.chunks_exact(bank.len()) {
                println!("{}", csv(&score(&bank, row, method)?))
            }
        }
    }
    Ok(())
}
