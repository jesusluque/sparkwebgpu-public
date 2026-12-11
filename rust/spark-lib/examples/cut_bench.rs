//! The compact pool's traversal timed on a car directory (CompactPagedCut,
//! as the C ABI runs it): every page whose runs decode lands (a sparse copy
//! keeps only those fetched), then the cut at athenea's camera.
//! cargo run --release --example cut_bench -- <dir> [tau] [height] [reps] [threads]
//! [slots]
//! (threads 0: the machine's; the cut checked against one walk's. slots:
//! a pool of that many, the pages landed as the cut asks for them, until it
//! asks for none new; without it every page that decodes lands)
use anyhow::Result;
use glam::Vec3A;
use spark_lib::athc_compact::{decode_runs, CompactAsset};
use spark_lib::athc_v3::{parse_v3, SectionId};
use spark_lib::compact_pool::{CompactPagedCut, CompactView, Foveation, ViewFrustum};
use spark_lib::lod_cut::CompactQuant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let tau: f64 = args.get(2).map_or(1.0, |s| s.parse().unwrap());
    let height: f64 = args.get(3).map_or(1080.0, |s| s.parse().unwrap());
    let reps: usize = args.get(4).map_or(5, |s| s.parse().unwrap());
    let threads: usize = args.get(5).map_or(0, |s| s.parse().unwrap());
    let demand: Option<u32> = args.get(6).map(|s| s.parse().unwrap());
    let aspect = 16.0 / 9.0;
    let fov_y: f64 = std::env::var("CUT_FOV").ok().and_then(|v| v.parse().ok()).unwrap_or(30.0);
    let asset = CompactAsset::from_bytes(&std::fs::read(format!("{dir}/car.cmpa"))?)?;
    let mut files: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "athc")).collect();
    files.sort();
    // Each page's place in its file (offset, stored bytes, box).
    let mut index = vec![];
    for f in &files {
        let bytes = std::fs::read(f)?;
        let layout = parse_v3(&bytes)?;
        let k4 = layout.sections.iter().position(|s| s.id == SectionId::Compact).unwrap();
        let pages: Vec<(u64, usize, [f32; 6])> = layout.blocks.iter().enumerate().map(|(p, b)| (b.spans[k4].offset, b.spans[k4].stored as usize, std::array::from_fn(|i| f32::from_bits(layout.pages[p].compact[i])))).collect();
        index.push(pages);
    }
    let total: u32 = index.iter().map(|p| p.len() as u32).sum();
    let quant = CompactQuant { centre_bits: 9, eps_bits: 8, rho_bits: 7, theta_bits: 6, axis_bits: 5 };
    let slots = demand.unwrap_or(total);
    let mut cut = CompactPagedCut::new(files.len(), slots, 3072, Some(quant), Some((&asset.occlusion, asset.occlusion_box)), false)?;
    let read = |k: usize, p: usize| -> Option<(usize, Vec<u8>)> {
        use std::io::{Read, Seek};
        let (off, len, _) = index[k][p];
        let mut f = std::fs::File::open(&files[k]).ok()?;
        f.seek(std::io::SeekFrom::Start(off)).ok()?;
        let mut b = vec![0u8; len];
        f.read_exact(&mut b).ok()?;
        decode_runs(&b).ok()
    };
    let mut slot = 0u32;
    let mut resident = std::collections::HashSet::new();
    let mut land = |cut: &mut CompactPagedCut, k: usize, p: usize, slot: &mut u32| -> Result<bool> {
        if *slot >= slots || !resident.insert((k, p)) {
            return Ok(false);
        }
        let Some((n, raw)) = read(k, p) else { return Ok(false) };
        cut.land_raw(k, p as u32, *slot, n as u32, &raw, &index[k][p].2)?;
        *slot += 1;
        Ok(true)
    };
    if demand.is_none() {
        for k in 0..files.len() {
            for p in 0..index[k].len() {
                land(&mut cut, k, p, &mut slot)?;
            }
        }
    } else {
        for k in 0..files.len() {
            land(&mut cut, k, 0, &mut slot)?;
        }
    }
    
    let st = |p: [f64; 3]| Vec3A::new(p[0] as f32, -p[2] as f32, p[1] as f32);
    let (o, t) = (st([4.378, 1.676, 5.854]), st([0.0, 0.553, 0.252]));
    let fwd = (t - o).normalize();
    let right = fwd.cross(Vec3A::Z).normalize();
    let up = right.cross(fwd);
    let mut m = [0.0f64; 16];
    for (c, v) in [right, up, -fwd, o].iter().enumerate() {
        m[c * 4] = v.x as f64;
        m[c * 4 + 1] = v.y as f64;
        m[c * 4 + 2] = v.z as f64;
    }
    m[15] = 1.0;
    // CUT_VIEW: 16 numbers, a view_to_object of one's own (column major).
    if let Ok(cv) = std::env::var("CUT_VIEW") {
        let x: Vec<f64> = cv.split_whitespace().map(|t| t.parse().unwrap()).collect();
        m.copy_from_slice(&x);
    }
    let pixel = 2.0 * (fov_y * std::f64::consts::PI / 360.0).tan() / height;
    let v = CompactView {
        view_to_object: m,
        pixel,
        tau,
        foveation: Some(Foveation::default_for(fov_y, aspect)),
        frustum: Some(ViewFrustum::for_camera(fov_y, aspect, 0.25, 0.5, 8.0)),
        occlusion: true,
        back_cull: true,
    };
    if demand.is_some() {
        cut.set_threads(0);
        for round in 0.. {
            let c = cut.traverse(&v)?;
            let mut landed = 0;
            for &(k, p) in &c.wanted {
                landed += land(&mut cut, k as usize, p as usize, &mut slot)? as usize;
            }
            eprintln!("round {round}: draw {} wanted {} landed {landed}", c.draw.len(), c.wanted.len());
            if landed == 0 {
                break;
            }
        }
    }
    eprintln!("{} pieces, {slot} of {slots} slots landed", files.len());
    cut.set_threads(1);
    let t0 = std::time::Instant::now();
    let one = cut.traverse(&v)?;
    eprintln!("one walk: draw {} wanted {} culled {} occluded {} leaves {} | {:.1} ms", one.draw.len(), one.wanted.len(), one.culled, one.occluded, one.leaves, t0.elapsed().as_secs_f64() * 1000.0);
    cut.set_threads(threads);
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        let c = cut.traverse(&v)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let same = c.draw == one.draw && c.wanted == one.wanted && (c.culled, c.occluded, c.leaves) == (one.culled, one.occluded, one.leaves);
        eprintln!("threads {threads}: draw {} wanted {} | {:.1} ms | same as one walk: {same}", c.draw.len(), c.wanted.len(), ms);
        assert!(same);
    }
    Ok(())
}
