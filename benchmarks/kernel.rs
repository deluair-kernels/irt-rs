use irt_core::{Grid, rasch_fit};
use std::{hint::black_box, time::Instant};
fn main() {
    let x = irt_cli::responses(
        "target/indicators.csv",
        6,
        Some("HighBP,HighChol,Stroke,HeartDiseaseorAttack,DiffWalk,Diabetes_binary"),
    )
    .unwrap();
    let grid = Grid::new(1, 48).unwrap();
    let mut scores = vec![0.; x.len() / 6];
    let start = Instant::now();
    let fit = rasch_fit(&x, 6, &grid, 500, 1e-12, &mut scores).unwrap();
    black_box(&scores);
    let elapsed = start.elapsed().as_secs_f64();
    assert!(fit.report.converged);
    for (row, &score) in x.as_chunks::<6>().0.iter().zip(&scores) {
        assert_eq!(score, fit.eap[row.iter().sum::<u8>() as usize]);
    }
    println!("{elapsed}");
    for v in fit.steps {
        println!("{v}")
    }
    for i in 0..6 {
        println!("{}", fit.covariance[i * 7].sqrt())
    }
    for v in fit.eap {
        println!("{v}")
    }
}
