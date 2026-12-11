//! spark_lib::compact_pool against the TypeScript (thread DG): the pool's
//! tables blob and layout, each page's slot bytes, and the traversal's draw
//! list and wanted pages, as test/unit/compactPoolGolden.test.ts recorded
//! them from CompactBandStreamer and CompactPagePool
//! (test/fixtures/athc/compact_pool.golden.json).

use serde_json::Value;
use spark_lib::athc_compact::CompactAsset;
use spark_lib::compact_pool::{prefix_bytes, CompactPagedCut, CompactPieceFile, CompactView, Foveation, PoolTables, ViewFrustum};
use spark_lib::lod_cut::CompactQuant;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../test/fixtures/athc/");

fn fnv(bytes: &[u8]) -> String {
    format!("{:016x}", spark_lib::athc_compact::fnv1a64(bytes))
}

fn u(v: &Value) -> u32 {
    v.as_u64().unwrap() as u32
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

#[test]
fn the_pool_and_the_cut_are_the_typescript_ones() {
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(format!("{DIR}compact_pool.golden.json")).unwrap()).unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert!(cases.len() >= 4);
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let asset = c["asset"].as_str().map(|a| CompactAsset::from_bytes(&std::fs::read(format!("{DIR}{a}")).unwrap()).unwrap());
        let files: Vec<Vec<u8>> = c["files"].as_array().unwrap().iter().map(|f| std::fs::read(format!("{DIR}{}", f.as_str().unwrap())).unwrap()).collect();
        let pieces: Vec<CompactPieceFile> = files
            .iter()
            .map(|b| {
                let n = prefix_bytes(&b[..256]).unwrap() as usize;
                CompactPieceFile::open(&b[..n], asset.as_ref()).unwrap()
            })
            .collect();
        // The header's constants, as the site's player reads them (0: none).
        for (p, want) in pieces.iter().zip(c["ior"].as_array().unwrap()) {
            let site = p.ior.filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.0);
            assert_eq!(site as f64, f(want), "{name}: ior");
        }
        let refs: Vec<&CompactPieceFile> = pieces.iter().collect();
        let slot_nodes = u(&c["slotNodes"]);
        let pool = PoolTables::new(&refs, slot_nodes).unwrap();

        // The tables blob and the layout.
        let bytes: Vec<u8> = pool.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(bytes.len() as u64, c["tables"]["bytes"].as_u64().unwrap(), "{name}: tables bytes");
        assert_eq!(fnv(&bytes), c["tables"]["fnv"].as_str().unwrap(), "{name}: tables blob");
        assert_eq!(pool.table_words, u(&c["tableWords"]), "{name}");
        assert_eq!(pool.layout.slot_words, u(&c["slotWords"]), "{name}");
        assert_eq!(pool.slots_base, u(&c["slotsBase"]), "{name}");
        for (k, b) in c["pieceBase"].as_array().unwrap().iter().enumerate() {
            let p = pool.pieces[k];
            assert_eq!((p.codebook, p.materials, p.cluster_base), (u(&b["codebook"]), u(&b["materials"]), u(&b["clusterBase"])), "{name}: piece {k}");
        }
        let words = &c["layout"]["words"];
        let names = ["posX", "posY", "posZ", "albedo", "opacity", "scale", "rotation", "normal", "curvature", "material", "cluster", "weights", "weights1", "weights2", "shadow"];
        for (k, n) in names.iter().enumerate() {
            assert_eq!(pool.layout.planes[k], u(&words[n]), "{name}: plane {n}");
        }
        assert_eq!(pool.basis, u(&words["basis"]), "{name}: basis");
        assert_eq!(pool.clusters, u(&c["layout"]["clusters"]), "{name}");
        assert_eq!(pool.materials, u(&c["layout"]["materials"]), "{name}");
        assert_eq!(pool.codebook_entries, u(&c["layout"]["codebookEntries"]), "{name}");

        // Each page's slot, and the trees.
        // Every case names it (the WASM's is global): all 0 exact.
        let quant = c["quant"].as_array().map(|q| {
            let b: Vec<u32> = q.iter().map(u).collect();
            CompactQuant { centre_bits: b[0], eps_bits: b[1], rho_bits: b[2], theta_bits: b[3], axis_bits: b[4] }
        });
        let occlusion = asset.as_ref().filter(|a| !a.occlusion.is_empty()).map(|a| (a.occlusion.as_slice(), a.occlusion_box));
        let skinned = pieces.iter().any(|p| p.tables.skinned);
        let mut cut = CompactPagedCut::new(pieces.len(), u(&c["slots"]), slot_nodes, quant, occlusion, skinned).unwrap();
        let writes = c["slotWrites"].as_array().unwrap();
        let mut slot = vec![0u8; pool.slot_bytes()];
        for e in c["pages"].as_array().unwrap() {
            let (k, page, s) = (u(&e["piece"]) as usize, u(&e["page"]), u(&e["slot"]));
            let p = &pieces[k];
            let (off, stored) = p.page_span(page as usize);
            let raw = p.page_raw(page as usize, &files[k][off as usize..off as usize + stored as usize]).unwrap();
            let n = p.row(page as usize).count as usize;
            pool.write_slot(&mut slot, k, page, n, &raw, &p.head(page as usize)).unwrap();
            let w = writes.iter().find(|w| u(&w["slot"]) == s).unwrap();
            assert_eq!(slot.len() as u64, w["bytes"].as_u64().unwrap(), "{name}: slot {s} bytes");
            assert_eq!(fnv(&slot), w["fnv"].as_str().unwrap(), "{name}: piece {k} page {page} slot {s}");
            cut.land_raw(k, page, s, n as u32, &raw, &p.page_box(page as usize)).unwrap();
        }

        // The view as the browser derives it from its camera.
        let t = &c["traversal"];
        let cam = &c["camera"];
        let (fov, aspect, height) = (f(&cam["fov"]), f(&cam["aspect"]), f(&cam["height"]));
        let pixel = 2.0 * (fov * std::f64::consts::PI / 360.0).tan() / height;
        assert_eq!(pixel as f32, f(&t["pixelScaleLimit"]) as f32, "{name}: pixel");
        let tau = f(&c["tau"]);
        let inst = t["instances"].as_object().unwrap().values().next().unwrap();
        let view: Vec<f64> = inst["viewToObjectCols"].as_array().unwrap().iter().map(f).collect();
        let foveation = Foveation::default_for(fov, aspect);
        for (got, key) in [(foveation.cone_fov0, "coneFov0"), (foveation.cone_fov, "coneFov"), (foveation.cone_foveate, "coneFoveate"), (foveation.behind_foveate, "behindFoveate")] {
            assert_eq!(got as f32, f(&inst[key]) as f32, "{name}: {key}");
        }
        let frustum = ViewFrustum::for_camera(fov, aspect, 0.25, 0.5, 8.0);
        let fr: Vec<f64> = inst["frustum"].as_array().unwrap().iter().map(f).collect();
        assert_eq!([frustum.tan_x as f32, frustum.tan_y as f32, (tau / frustum.out_tau).min(1.0) as f32], [fr[0] as f32, fr[1] as f32, fr[2] as f32], "{name}: frustum");
        let v = CompactView {
            view_to_object: view.try_into().unwrap(),
            pixel,
            tau,
            foveation: Some(foveation),
            frustum: Some(frustum),
            occlusion: c["occlusion"].as_bool().unwrap(),
            back_cull: t["backCullMin"].as_f64() == Some(-1.0),
        };
        let out = cut.traverse(&v).unwrap();
        let want: Vec<u32> = c["drawList"].as_array().unwrap().iter().map(u).collect();
        assert_eq!(out.draw, want, "{name}: the draw list");
        if let Some(w) = c["wanted"].as_array() {
            for (k, pages) in w.iter().enumerate() {
                let mut a: Vec<u32> = pages.as_array().unwrap().iter().map(u).collect();
                let mut b: Vec<u32> = out.wanted.iter().filter(|x| x.0 as usize == k).map(|x| x.1).collect();
                a.sort();
                b.sort();
                b.dedup();
                assert_eq!(a, b, "{name}: piece {k}'s wanted pages");
            }
        }
        eprintln!("{name}: {} drawn, {} culled, {} occluded", out.draw.len(), out.culled, out.occluded);
    }
}


/// Writes test/fixtures/athc/compact_pages.ior.athc: compact_pages.athc with
/// the header's constants (CNST, ior 1.5), its sections as they were.
/// `cargo test -p spark-lib --test compact_pool -- --ignored write_ior_fixture`
#[test]
#[ignore]
fn write_ior_fixture() {
    use spark_lib::athc_compact::{CompactPages, CompactStats, CompactTables};
    use spark_lib::athc_v3::{parse_v3, read_v3, v3_constants, write_v3_paged_compact};
    let bytes = std::fs::read(format!("{DIR}compact_pages.athc")).unwrap();
    let layout = parse_v3(&bytes).unwrap();
    let file = read_v3(&bytes).unwrap();
    let [at, n] = layout.compact_table;
    let tables = CompactTables::from_bytes(&bytes[at as usize..(at + n) as usize]).unwrap();
    let k4 = layout.sections.len() - 1;
    let piece = CompactPieceFile::open(&bytes, None).unwrap();
    let pages: Vec<Vec<u8>> = (0..piece.pages())
        .map(|p| {
            let s = layout.blocks[p].spans[k4];
            piece.page_raw(p, &bytes[s.offset as usize..][..s.stored as usize]).unwrap()
        })
        .collect();
    let heads = layout.pages.iter().map(|r| r.compact).collect();
    let compact = CompactPages { tables, pages, heads, stats: CompactStats::default(), runs: false, ior: 1.5 };
    let encodings: Vec<_> = layout.sections.iter().map(|s| (s.id, s.encoding)).collect();
    let encoding = move |id| encodings.iter().find(|(s, _)| *s == id).map_or(0, |e| e.1);
    let compression = layout.sections[0].compression;
    let (out, _) = write_v3_paged_compact(&file, &layout.pages, compression, &encoding, None, None, &compact).unwrap();
    assert_eq!(v3_constants(&out).map(|c| c.ior), Some(1.5));
    std::fs::write(format!("{DIR}compact_pages.ior.athc"), out).unwrap();
}
