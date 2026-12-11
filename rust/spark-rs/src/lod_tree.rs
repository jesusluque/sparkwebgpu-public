//! The LoD trees for JS: wasm_bindgen wrappers over spark-lib's `lod_cut`
//! (the trees and their traversal, in plain Rust), one `LodCut` a thread.

use std::cell::RefCell;

use itertools::izip;
use js_sys::{Array, Object, Reflect, Uint32Array, Uint8Array};
use spark_lib::lod_cut::{CompactQuant, CutSink, LodCut, TraverseInput, TraverseOut, TreeRange, WordSource};
use wasm_bindgen::prelude::*;

pub use spark_lib::lod_cut::LOD_ERROR_WORDS;

thread_local! {
    static STATE: RefCell<LodCut> = RefCell::new(LodCut::new());
}

/// A JS typed array as the core's word source: copied in chunks, never
/// whole into the heap.
struct JsWords(Uint32Array);

impl WordSource for JsWords {
    fn len(&self) -> usize {
        self.0.length() as usize
    }

    fn copy_to(&self, start: usize, out: &mut [u32]) {
        self.0.subarray(start as u32, (start + out.len()) as u32).copy_to(out);
    }
}

fn lod_id_object(lod_id: u32) -> Object {
    let result = Object::new();
    Reflect::set(&result, &JsValue::from_str("lodId"), &JsValue::from(lod_id)).unwrap();
    result
}

/// A tree's occlusion codebook (athenea's, 8 words an entry) and the
/// asset's box (min xyz, max xyz) in the tree's object space.
#[wasm_bindgen]
pub fn set_lod_occlusion_codebook(lod_id: u32, codebook: Uint32Array, bounds: &[f32]) -> Result<(), JsValue> {
    if bounds.len() != 6 {
        return Err(JsValue::from_str("occlusion bounds: 6 floats"));
    }
    STATE.with_borrow_mut(|state| {
        let words = codebook.to_vec();
        let bounds: [f32; 6] = bounds.try_into().unwrap();
        state.set_occlusion_codebook(lod_id, words, bounds).map_err(|e| JsValue::from_str(&e))
    })
}

#[wasm_bindgen]
pub fn new_lod_tree(capacity: u32, slot: Option<u32>, compact: Option<bool>) -> Result<Object, JsValue> {
    let lod_id = STATE.with_borrow_mut(|state| state.new_tree(capacity, slot, compact.unwrap_or(false)));
    Ok(lod_id_object(lod_id))
}

#[wasm_bindgen]
pub fn new_shared_lod_tree(orig_lod_id: u32) -> Result<Object, JsValue> {
    let lod_id = STATE.with_borrow_mut(|state| state.new_shared_tree(orig_lod_id)).map_err(|e| JsValue::from_str(&e))?;
    Ok(lod_id_object(lod_id))
}

#[wasm_bindgen]
pub fn init_lod_tree(num_splats: u32, lod_tree: Uint32Array, lod_error: Option<Uint32Array>, lod_occlusion: Option<Uint32Array>) -> Result<Object, JsValue> {
    let (tree, error, occlusion) = (JsWords(lod_tree), lod_error.map(JsWords), lod_occlusion.map(JsWords));
    let lod_id = STATE.with_borrow_mut(|state| state.init_tree(num_splats, &tree, error.as_ref(), occlusion.as_ref()));
    Ok(lod_id_object(lod_id))
}

#[wasm_bindgen]
pub fn dispose_lod_tree(lod_id: u32) {
    STATE.with_borrow_mut(|state| state.dispose_tree(lod_id))
}

#[wasm_bindgen]
pub fn update_lod_trees(lod_ids: &[u32], page_bases: &[u32], chunk_bases: &[u32], counts: &[u32], lod_trees: &Array, lod_errors: Option<Array>, lod_occlusions: Option<Array>) -> Result<Object, JsValue> {
    STATE.with_borrow_mut(|state| {
        for (k, (&lod_id, &page_base, &chunk_base, &count, lod_tree_data)) in izip!(lod_ids, page_bases, chunk_bases, counts, lod_trees.iter()).enumerate() {
            let lod_error = lod_errors.as_ref().map(|a| a.get(k as u32)).filter(|e| !e.is_falsy()).map(|e| JsWords(Uint32Array::from(e)));
            let lod_occlusion = lod_occlusions.as_ref().map(|a| a.get(k as u32)).filter(|e| !e.is_falsy()).map(|e| JsWords(Uint32Array::from(e)));
            let tree = (!lod_tree_data.is_falsy()).then(|| JsWords(Uint32Array::from(lod_tree_data)));
            let data = tree.as_ref().map(|t| (t, lod_error.as_ref(), lod_occlusion.as_ref()));
            state.update_trees(std::iter::once(TreeRange { lod_id, page_base, chunk_base, count, data }));
        }
        Ok(Object::new())
    })
}

/// Pages of a compact tree (`new_lod_tree(.., compact = true)`, thread CQ):
/// for each range, `pages[k]` the page's traversal input (spark-lib
/// `athc_compact::traversal_input`: its position planes then the
/// traversal's, 22 bytes a node) or falsy to evict it, and its box (lo xyz,
/// hi xyz) in `boxes[6k..]`. A range is one page: `chunk_base >> 16` its
/// page in the tree's virtual space, `page_base` its pool slot's first node.
#[wasm_bindgen]
pub fn update_compact_lod_trees(lod_ids: &[u32], page_bases: &[u32], chunk_bases: &[u32], counts: &[u32], pages: &Array, boxes: &[f32]) -> Result<(), JsValue> {
    if boxes.len() != 6 * lod_ids.len() || page_bases.len() != lod_ids.len() || chunk_bases.len() != lod_ids.len() || counts.len() != lod_ids.len() {
        return Err(JsValue::from_str("update_compact_lod_trees: ranges of different lengths"));
    }
    STATE.with_borrow_mut(|state| {
        for (k, page) in pages.iter().enumerate() {
            let input = if page.is_falsy() { None } else { Some(Uint8Array::from(page).to_vec()) };
            state.put_compact_page(lod_ids[k], page_bases[k], chunk_bases[k], counts[k], input.as_deref(), &boxes[6 * k..6 * k + 6]).map_err(|e| JsValue::from_str(&e))?;
        }
        Ok(())
    })
}

#[wasm_bindgen]
pub fn get_lod_tree_level(lod_id: u32, level: u32) -> anyhow::Result<Object, JsValue> {
    let output_nodes = STATE.with_borrow(|state| state.tree_level(lod_id, level)).map_err(|e| JsValue::from_str(&e))?;
    let output = Uint32Array::new_with_length(output_nodes.len() as u32);
    output.copy_from(&output_nodes);
    let result = Object::new();
    Reflect::set(&result, &JsValue::from_str("indices"), &JsValue::from(output)).unwrap();
    Ok(result)
}

/// The cut in JS typed arrays, an instance's indices in rows of 16384.
struct JsSink {
    neighbours: bool,
    arrays: Vec<[Option<Uint32Array>; 6]>,
    counts: Vec<usize>,
}

impl CutSink for JsSink {
    fn start(&mut self, inst: usize, cut: usize, culled: usize) {
        if self.arrays.len() <= inst {
            self.arrays.resize_with(inst + 1, Default::default);
            self.counts.resize(inst + 1, 0);
        }
        self.counts[inst] = cut;
        let rows = cut.div_ceil(16384);
        let a = &mut self.arrays[inst];
        a[0] = Some(Uint32Array::new_with_length((rows * 16384) as u32));
        if self.neighbours {
            for f in [1, 2, 3, 5] {
                a[f] = Some(Uint32Array::new_with_length(cut as u32));
            }
            a[4] = Some(Uint32Array::new_with_length(culled as u32));
        }
    }

    fn put(&mut self, inst: usize, field: usize, at: usize, data: &[u32]) {
        if let Some(arr) = &self.arrays[inst][field] {
            arr.subarray(at as u32, (at + data.len()) as u32).copy_from(data);
        }
    }
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn traverse_lod_trees(
    max_splats: u32, pixel_scale_limit: f32, _last_pixel_limit: Option<f32>,
    lod_ids: &[u32], root_pages: &[u32],
    view_to_objects: &[f32], lod_scales: &[f32],
    behind_foveates: &[f32], cone_foveates: &[f32],
    cone_fov0s: &[f32], cone_fovs: &[f32],
    error_limit: Option<f32>, back_cull_min: Option<f32>, occlusion_cull: Option<bool>,
    error_size_k: Option<f32>, neighbours: Option<bool>,
    // The compact path (thread CU): a stack, not the heap (the same cut while the budget does not bind).
    unordered: Option<bool>,
    // The node pool's worker (thread CU): the cut in chunks (`parts`), any instance, never whole in the heap.
    stream: Option<bool>,
    // The view's frustum by instance (thread CU round 11): [tanX, tanY,
    // outside] each, the tangents with their margin; outside < 1 weighs a
    // node wholly outside it. None: no frustum.
    frustums: Option<Box<[f32]>>,
) -> anyhow::Result<Object, JsValue> {
    let frustums: &[f32] = frustums.as_deref().unwrap_or(&[]);
    let neighbours_on = neighbours.unwrap_or(false);
    let stream = stream.unwrap_or(false);
    let mut sink = JsSink { neighbours: neighbours_on, arrays: vec![], counts: vec![] };
    let mut ssink = JsStreamSink { parts: Array::new(), culled: Array::new() };
    let input = TraverseInput {
        max_splats, pixel_scale_limit, last_pixel_limit: _last_pixel_limit,
        lod_ids, root_pages, view_to_objects, lod_scales,
        behind_foveates, cone_foveates, cone_fov0s, cone_fovs, frustums,
        error_limit, back_cull_min, occlusion_cull, error_size_k, neighbours,
        unordered: unordered.unwrap_or(false), stream, threads: 1,
    };
    let out = STATE.with_borrow_mut(|state| {
        let s: &mut dyn CutSink = if stream { &mut ssink } else { &mut sink };
        state.traverse(&input, s)
    }).map_err(|e| JsValue::from_str(&e))?;
    let TraverseOut { lod_ids: out_ids, touched, min_pixel_scale, output_size, frontier_size, leaf_count, culled_count, occluded_count } = out;
    let instance_indices = Array::new();
    for (inst_index, arrays) in sink.arrays.iter().enumerate() {
        let result = Object::new();
        Reflect::set(&result, &JsValue::from_str("lodId"), &JsValue::from(out_ids[inst_index])).unwrap();
        Reflect::set(&result, &JsValue::from_str("numSplats"), &JsValue::from(sink.counts[inst_index] as u32)).unwrap();
        for (f, name) in ["indices", "parents", "firstKids", "kidCounts", "culled", "screens"].into_iter().enumerate() {
            if let Some(a) = &arrays[f] {
                Reflect::set(&result, &JsValue::from_str(name), &JsValue::from(a)).unwrap();
            }
        }
        instance_indices.push(&JsValue::from(result));
    }

    let out_chunks = Array::new();

    for &(inst_index, chunk) in touched.iter() {
        let pair = Array::new();
        pair.push(&JsValue::from(inst_index));
        pair.push(&JsValue::from(chunk));
        out_chunks.push(&JsValue::from(pair));
    }

    let result = Object::new();
    Reflect::set(&result, &JsValue::from_str("pixelLimit"), &JsValue::from(min_pixel_scale)).unwrap();
    Reflect::set(&result, &JsValue::from_str("instanceIndices"), &JsValue::from(instance_indices)).unwrap();
    Reflect::set(&result, &JsValue::from_str("chunks"), &JsValue::from(out_chunks)).unwrap();
    Reflect::set(&result, &JsValue::from_str("outputSize"), &JsValue::from(output_size)).unwrap();
    Reflect::set(&result, &JsValue::from_str("frontierSize"), &JsValue::from(frontier_size)).unwrap();
    Reflect::set(&result, &JsValue::from_str("leafCount"), &JsValue::from(leaf_count)).unwrap();
    Reflect::set(&result, &JsValue::from_str("culledCount"), &JsValue::from(culled_count)).unwrap();
    Reflect::set(&result, &JsValue::from_str("occludedCount"), &JsValue::from(occluded_count)).unwrap();
    if stream {
        Reflect::set(&result, &JsValue::from_str("parts"), &ssink.parts).unwrap();
        Reflect::set(&result, &JsValue::from_str("culled"), &ssink.culled).unwrap();
    }
    Ok(result)
}

/// The streamed cut in JS: a part a chunk ({numSplats, indices, parents,
/// firstKids, kidCounts, screens}), the culled nodes' chunks apart.
struct JsStreamSink {
    parts: Array,
    culled: Array,
}

impl CutSink for JsStreamSink {
    fn start(&mut self, _: usize, _: usize, _: usize) {}

    fn put(&mut self, _inst: usize, field: usize, _at: usize, data: &[u32]) {
        let a = Uint32Array::new_with_length(data.len() as u32);
        a.copy_from(data);
        if field == 4 {
            self.culled.push(&a);
            return;
        }
        if field == 0 {
            let part = Object::new();
            Reflect::set(&part, &JsValue::from_str("numSplats"), &JsValue::from(data.len() as u32)).unwrap();
            Reflect::set(&part, &JsValue::from_str("indices"), &a).unwrap();
            self.parts.push(&part);
            return;
        }
        let name = ["indices", "parents", "firstKids", "kidCounts", "culled", "screens"][field];
        let last = self.parts.get(self.parts.length() - 1);
        Reflect::set(&last, &JsValue::from_str(name), &a).unwrap();
    }

    fn reset(&mut self) {
        self.parts = Array::new();
        self.culled = Array::new();
    }
}

#[wasm_bindgen]
pub fn dynamic_traverse_lod_trees(
    max_splats: u32, pixel_scale_limit: f32, _last_pixel_limit: Option<f32>,
    lod_ids: &[u32], root_pages: &[u32],
    view_to_objects: &[f32], lod_scales: &[f32],
    behind_foveates: &[f32], cone_foveates: &[f32],
    cone_fov0s: &[f32], cone_fovs: &[f32],
    error_limit: Option<f32>, _back_cull_min: Option<f32>, _occlusion_cull: Option<bool>,
    error_size_k: Option<f32>,
) -> anyhow::Result<Object, JsValue> {
    let input = TraverseInput {
        max_splats, pixel_scale_limit, last_pixel_limit: _last_pixel_limit,
        lod_ids, root_pages, view_to_objects, lod_scales,
        behind_foveates, cone_foveates, cone_fov0s, cone_fovs,
        error_limit, error_size_k,
        ..Default::default()
    };
    let out = STATE.with_borrow_mut(|state| state.dynamic_traverse(&input)).map_err(|e| JsValue::from_str(&e))?;

    let instance_indices = Array::new();
    for (lod_id, output_u32) in out.instances.iter() {
        let rows = output_u32.len().div_ceil(16384);
        let capacity = rows * 16384;
        let output = Uint32Array::new_with_length(capacity as u32);
        output.subarray(0, output_u32.len() as u32).copy_from(output_u32);

        let result = Object::new();
        Reflect::set(&result, &JsValue::from_str("lodId"), &JsValue::from(*lod_id)).unwrap();
        Reflect::set(&result, &JsValue::from_str("numSplats"), &JsValue::from(output_u32.len() as u32)).unwrap();
        Reflect::set(&result, &JsValue::from_str("indices"), &JsValue::from(output)).unwrap();
        instance_indices.push(&JsValue::from(result));
    }

    let out_chunks = Array::new();
    for &(lod_id, chunk) in out.touched.iter() {
        let pair = Array::new();
        pair.push(&JsValue::from(lod_id));
        pair.push(&JsValue::from(chunk));
        out_chunks.push(&JsValue::from(pair));
    }

    let result = Object::new();
    Reflect::set(&result, &JsValue::from_str("pixelLimit"), &JsValue::from(out.pixel_limit)).unwrap();
    Reflect::set(&result, &JsValue::from_str("instanceIndices"), &JsValue::from(instance_indices)).unwrap();
    Reflect::set(&result, &JsValue::from_str("chunks"), &JsValue::from(out_chunks)).unwrap();
    Reflect::set(&result, &JsValue::from_str("outputSize"), &JsValue::from(out.output_size)).unwrap();
    Reflect::set(&result, &JsValue::from_str("leafCount"), &JsValue::from(out.leaf_count)).unwrap();
    Reflect::set(&result, &JsValue::from_str("missingCount"), &JsValue::from(out.missing_count)).unwrap();
    Ok(result)
}

/// Sets the quantization of the compact pages that land from now on (all 0:
/// exact, 20-byte nodes; QUANT_RECORD_BITS: 12-byte records).
#[wasm_bindgen]
pub fn set_compact_quant(centre_bits: u32, eps_bits: u32, rho_bits: u32, theta_bits: u32, axis_bits: u32) {
    STATE.with_borrow_mut(|state| state.set_compact_quant(CompactQuant { centre_bits, eps_bits, rho_bits, theta_bits, axis_bits }));
}

/// What the LoD trees hold, in bytes (thread CU round 10: the WASM heap's
/// breakdown), as a JS object: each shared node store's records, page
/// tables and maps, and the traversal's buffers. The heap itself (the
/// memory's size) is the worker's `wasmMemory`.
#[wasm_bindgen]
pub fn lod_memory_report() -> JsValue {
    let o = js_sys::Object::new();
    STATE.with_borrow(|state| {
        for (k, v) in state.memory_report() {
            js_sys::Reflect::set(&o, &JsValue::from_str(k), &JsValue::from_f64(v)).ok();
        }
    });
    o.into()
}
