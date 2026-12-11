//! A zonal (skinned) cloud's transfer and skin statistics (thread DD).
use spark_lib::athc::{high_half, low_half};
fn main() -> anyhow::Result<()> {
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path)?;
        let f = spark_lib::athc_v3::read_v3(&bytes)?;
        let mut blocks: Vec<&spark_lib::athc::AthcBlock> = f.chunks.iter().collect();
        for (_, b) in &f.levels { blocks.push(b); }
        let mut mx = [0f32; 5];
        let mut mn = [f32::MAX; 5];
        let mut hist = vec![0usize; 40];
        let mut joints_max = 0u32;
        let mut shadow = std::collections::HashSet::new();
        let mut n = 0usize;
        let per_skin = f.extra.skin_influences as usize + f.extra.skin_gradient_words as usize;
        let mut ratio_max = [0f32; 2];
        for b in &blocks {
            let tw = b.transfer.len() / b.n.max(1);
            for i in 0..b.n {
                n += 1;
                for v in 0..10 {
                    let w = b.transfer[tw * i + v / 2];
                    let x = if v % 2 == 0 { low_half(w) } else { high_half(w) };
                    let k = v % 5;
                    mx[k] = mx[k].max(x);
                    mn[k] = mn[k].min(x);
                    if k == 2 { hist[((x.max(1e-12)).log2() + 30.0).clamp(0.0, 39.0) as usize] += 1; }
                    if k >= 3 {
                        let z0 = { let w = b.transfer[tw * i + (v - k + 2) / 2]; if (v - k + 2) % 2 == 0 { low_half(w) } else { high_half(w) } };
                        if z0 > 1e-3 { ratio_max[k - 3] = ratio_max[k - 3].max((x / z0).abs()); }
                    }
                }
                let sw = b.shadow_bits.len() / b.n.max(1);
                if sw > 0 { shadow.insert((b.shadow_bits[sw * i], b.shadow_bits[sw * i + 1])); }
                if per_skin > 0 && b.skin.len() == per_skin * b.n {
                    for k in 0..f.extra.skin_influences as usize {
                        let (j, w) = spark_lib::athc_skin::unpack_influence(b.skin[per_skin * i + k]);
                        if w > 0.0 { joints_max = joints_max.max(j); }
                    }
                }
            }
        }
        println!("{path}: {n} nodes, transfer count {}, influences {} gradients {}", f.extra.transfer_count, f.extra.skin_influences, f.extra.skin_gradient_words);
        println!("  min {mn:?}\n  max {mx:?}\n  |z1/z0| max {:?}, |z2/z0| ...", ratio_max);
        println!("  z0 log2 hist (from 2^-30): {:?}", hist);
        println!("  distinct shadow masks {} , largest joint {joints_max}", shadow.len());
    }
    Ok(())
}
