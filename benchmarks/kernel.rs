use irt_core::*;
use std::{
    hint::black_box,
    io::{self, Read},
    time::Instant,
};
fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut tokens = input.split_whitespace();
    let mut next = || tokens.next().unwrap().parse::<f64>().unwrap();
    let n = next() as usize;
    let k = next() as usize;
    let q = next() as usize;
    let repeats = next() as usize;
    let bank: Vec<_> = (0..k)
        .map(|_| Item {
            model: Model::Rasch,
            a: vec![1.],
            steps: vec![next()],
            c: 0.,
        })
        .collect();
    let x: Vec<_> = (0..n * k).map(|_| next() as u8).collect();
    let grid = Grid::new(1, q).unwrap();
    let mut post = ScalarEap::new(&bank, &grid).unwrap();
    let mut out = vec![0.; n];
    for _ in 0..10 {
        let start = Instant::now();
        for _ in 0..repeats {
            post.batch(black_box(&x), black_box(&mut out)).unwrap();
        }
        let elapsed = start.elapsed().as_secs_f64();
        let sum: f64 = out.iter().map(|v| v * v).sum();
        let fixed: i64 = out.iter().map(|v| (v * v * 1e9).round() as i64).sum();
        println!("{elapsed} {sum:.17} {fixed}")
    }
}
