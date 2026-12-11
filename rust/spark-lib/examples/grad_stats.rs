//! A skinned cloud's weight gradients (thread DD): their range, for a quantization.
use spark_lib::athc::{high_half, low_half};
fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).unwrap();
    let f = spark_lib::athc_v3::read_v3(&std::fs::read(&path)?)?;
    let (inf, g) = (f.extra.skin_influences as usize, f.extra.skin_gradient_words as usize);
    let per = inf + g;
    let mut hist = vec![0usize; 48];
    let (mut zero, mut n, mut mx) = (0usize, 0usize, 0f32);
    let mut node_max = Vec::new();
    for c in &f.chunks {
        for i in 0..c.n {
            let mut m = 0f32;
            for k in 0..g {
                let w = c.skin[per * i + inf + k];
                for v in [low_half(w), high_half(w)] {
                    n += 1;
                    if v == 0.0 { zero += 1; continue; }
                    let a = v.abs();
                    mx = mx.max(a);
                    m = m.max(a);
                    hist[(a.log2() + 30.0).clamp(0.0, 47.0) as usize] += 1;
                }
            }
            node_max.push(m);
        }
    }
    node_max.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| node_max[((node_max.len() - 1) as f64 * p) as usize];
    println!("{n} gradient halves, {zero} zero, largest {mx}; per-node max p50 {} p90 {} p99 {} max {}", q(0.5), q(0.9), q(0.99), q(1.0));
    println!("log2 hist from 2^-30: {:?}", hist);
    Ok(())
}
