//! The C ABI on test/fixtures/athc/compact_pool.golden.json (the browser's
//! bytes and cut, test/unit/compactPoolGolden.test.ts): through the exported
//! functions only, from the pieces' paths.

use std::ffi::CString;

use serde_json::Value;
use spark_lodcut::*;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../test/fixtures/athc/");

fn u(v: &Value) -> u32 {
    v.as_u64().unwrap() as u32
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn ok(r: i32) {
    if r != 0 {
        panic!("{}", unsafe { std::ffi::CStr::from_ptr(lc_last_error()) }.to_string_lossy());
    }
}

#[test]
fn the_c_abi_gives_the_browsers_bytes_and_cut() {
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(format!("{DIR}compact_pool.golden.json")).unwrap()).unwrap();
    for c in golden["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        unsafe {
            let asset = match c["asset"].as_str() {
                Some(a) => {
                    let p = CString::new(format!("{DIR}{a}")).unwrap();
                    let h = lc_asset_open(p.as_ptr());
                    assert!(!h.is_null());
                    h
                }
                None => std::ptr::null_mut(),
            };
            let pieces: Vec<*mut LcPiece> = c["files"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    let p = CString::new(format!("{DIR}{}", f.as_str().unwrap())).unwrap();
                    let h = lc_piece_open(p.as_ptr(), asset);
                    assert!(!h.is_null(), "{name}");
                    h
                })
                .collect();
            for (&p, want) in pieces.iter().zip(c["ior"].as_array().unwrap()) {
                let mut ior = 0f32;
                let found = lc_piece_ior(p, &mut ior);
                let mut info = std::mem::zeroed::<LcPieceInfo>();
                ok(lc_piece_info(p, &mut info));
                assert_eq!(found as u32, info.has_constants, "{name}");
                if f(want) > 0.0 {
                    assert_eq!((found, ior as f64), (1, f(want)), "{name}: ior");
                } else {
                    assert!(found == 0 && ior.is_nan() && info.ior.is_nan(), "{name}: no constants");
                }
            }
            let consts: Vec<*const LcPiece> = pieces.iter().map(|&p| p as *const LcPiece).collect();
            let quant: Option<Vec<u32>> = c["quant"].as_array().map(|q| q.iter().map(u).collect());
            let pool = lc_pool_new(consts.as_ptr(), consts.len() as u32, u(&c["slots"]), u(&c["slotNodes"]), quant.as_ref().map_or(std::ptr::null(), |q| q.as_ptr()), asset);
            assert!(!pool.is_null(), "{name}");
            let mut layout = std::mem::zeroed::<LcPoolLayout>();
            ok(lc_pool_layout(pool, &mut layout));
            assert_eq!((layout.table_words, layout.slot_words, layout.slots_base), (u(&c["tableWords"]), u(&c["slotWords"]), u(&c["slotsBase"])), "{name}");
            let mut words = 0usize;
            let t = lc_pool_tables(pool, &mut words);
            let blob = std::slice::from_raw_parts(t as *const u8, 4 * words);
            assert_eq!(format!("{:016x}", spark_lib::athc_compact::fnv1a64(blob)), c["tables"]["fnv"].as_str().unwrap(), "{name}");
            let mut slot = vec![0u8; lc_pool_slot_bytes(pool)];
            for e in c["pages"].as_array().unwrap() {
                let (k, page, s) = (u(&e["piece"]), u(&e["page"]), u(&e["slot"]));
                let (mut raw, mut len) = (std::ptr::null(), 0usize);
                ok(lc_piece_read_page(pieces[k as usize], page, &mut raw, &mut len));
                ok(lc_pool_land(pool, k, page, s, raw, len, slot.as_mut_ptr(), slot.len()));
                let w = c["slotWrites"].as_array().unwrap().iter().find(|w| u(&w["slot"]) == s).unwrap();
                assert_eq!(format!("{:016x}", spark_lib::athc_compact::fnv1a64(&slot)), w["fnv"].as_str().unwrap(), "{name}: slot {s}");
            }
            let cam = &c["camera"];
            let (fov, aspect, height) = (f(&cam["fov"]), f(&cam["aspect"]), f(&cam["height"]));
            let inst = c["traversal"]["instances"].as_object().unwrap().values().next().unwrap();
            let view: Vec<f64> = inst["viewToObjectCols"].as_array().unwrap().iter().map(f).collect();
            let fov_ = lc_default_foveation(fov, aspect);
            let fr = lc_view_frustum(fov, aspect, 0.25, 0.5, 8.0);
            let v = LcView {
                view_to_object: view.try_into().unwrap(),
                pixel: lc_view_pixel(fov, height),
                tau: f(&c["tau"]),
                foveation: &fov_,
                frustum: &fr,
                occlusion: c["occlusion"].as_bool().unwrap() as u32,
                back_cull: 1,
            };
            let mut cut = std::mem::zeroed::<LcCut>();
            ok(lc_pool_traverse(pool, &v, &mut cut));
            let draw = std::slice::from_raw_parts(cut.draw, cut.draw_len);
            let want: Vec<u32> = c["drawList"].as_array().unwrap().iter().map(u).collect();
            assert_eq!(draw, &want[..], "{name}: the draw list");
            assert!(cut.wanted_len > 0);
            // One walk (the parallel pieces' default aside): the same cut.
            let wanted = std::slice::from_raw_parts(cut.wanted, 2 * cut.wanted_len).to_vec();
            let counts = (cut.culled, cut.occluded, cut.leaves);
            ok(lc_pool_set_threads(pool, 1));
            ok(lc_pool_traverse(pool, &v, &mut cut));
            assert_eq!(std::slice::from_raw_parts(cut.draw, cut.draw_len), &want[..], "{name}: one walk's draw list");
            assert_eq!(std::slice::from_raw_parts(cut.wanted, 2 * cut.wanted_len), &wanted[..], "{name}: one walk's pages");
            assert_eq!((cut.culled, cut.occluded, cut.leaves), counts, "{name}: one walk's counts");
            lc_pool_free(pool);
            for p in pieces {
                lc_piece_free(p);
            }
            lc_asset_free(asset);
        }
    }
}

#[test]
fn errors_come_back_as_messages() {
    unsafe {
        let p = CString::new("/nonexistent.athc").unwrap();
        assert!(lc_piece_open(p.as_ptr(), std::ptr::null()).is_null());
        let msg = std::ffi::CStr::from_ptr(lc_last_error()).to_string_lossy().into_owned();
        assert!(!msg.is_empty());
        assert_eq!(lc_pool_evict(std::ptr::null_mut(), 0, 0, 0), -1);
    }
}
