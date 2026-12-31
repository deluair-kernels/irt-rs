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
    let a: Vec<_> = env::args().collect();
    if a.len() < 4 {
        return Err("usage: irt eap|map|mle|wle|em|mhrm BANK RESPONSES [order] [iterations] OR irt info BANK THETA".into());
    }
    if a[1] == "dif" {
        let mut y = vec![];
        let mut group = vec![];
        let mut strata = vec![];
        for row in fs::read_to_string(&a[3])?.lines() {
            let fields: Vec<_> = row.split(',').collect();
            if fields.len() != 3 {
                return Err("expected response,group,stratum".into());
            }
            y.push(fields[0].parse()?);
            group.push(fields[1].parse()?);
            strata.push(fields[2].parse::<usize>()?)
        }
        match a[2].as_str() {
            "mh" => {
                let result = mantel_haenszel(&y, &group, &strata)?;
                println!("{},{}", result.odds_ratio, result.test.statistic)
            }
            "logistic" => {
                let matching: Vec<_> = strata.iter().map(|&s| s as f64).collect();
                let result = logistic_dif(&y, &group, &matching)?;
                println!(
                    "{},{},{}",
                    result.uniform.statistic, result.interaction.statistic, result.joint.statistic
                )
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
    let mut x = Vec::new();
    for line in fs::read_to_string(&a[3])?.lines() {
        let start = x.len();
        for v in line.split(',') {
            x.push(if v.trim() == "." {
                NA
            } else {
                v.trim().parse()?
            })
        }
        if x.len() - start != bank.len() {
            return Err("wrong response width".into());
        }
    }
    if x.is_empty() {
        return Err("empty responses".into());
    }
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
