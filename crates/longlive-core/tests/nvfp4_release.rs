//! The LongLive 2.0 NVFP4 release's quantizers against a transcription of
//! their sources (scripts/reference/make_nvfp4_release_fixture.py):
//! TransformerEngine's NVFP4 recipe and FourOverSix's 4/6 MSE rule, bit for
//! bit (codes, scales, tensor scales, decoded activations), the stored
//! `model_4o6.pt` layout, and the 4-bit K/V cache's quantize / dequantize.

use longlive_core::{
    quant::{Fp4Recipe, Nvfp4, kv4_quantize, kv4_value},
    weights::{SafetensorsDir, WeightSource},
};

fn fixture() -> SafetensorsDir {
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nvfp4_release/fixture.safetensors");
    SafetensorsDir::open(&d).unwrap()
}

fn f32s(f: &SafetensorsDir, name: &str) -> Vec<f32> {
    let (_, shape, _) = f.raw(name).unwrap();
    f.get(name, &shape).unwrap()
}

fn bytes(f: &SafetensorsDir, name: &str) -> Vec<u8> {
    f.raw(name).unwrap().2.to_vec()
}

/// One code per value from a packed matrix.
fn codes(q: &Nvfp4) -> Vec<u8> {
    (0..q.rows)
        .flat_map(|r| (0..q.cols).map(move |c| (r, c)))
        .map(|(r, c)| q.code(r, c))
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn transformer_engine_weight_and_activation() {
    let f = fixture();
    let w = f32s(&f, "te_w");
    let q = Nvfp4::quantize_with(&w, 48, 64, true, Fp4Recipe::Te);
    assert_eq!(codes(&q), bytes(&f, "te_w.codes"));
    assert_eq!(q.scales, bytes(&f, "te_w.scales"));
    assert_eq!(q.alpha.to_bits(), f32s(&f, "te_w.dec")[0].to_bits());
    let x = f32s(&f, "te_x");
    assert_eq!(
        bits(&Nvfp4::round_rows_with(&x, 64, Fp4Recipe::Te)),
        bits(&f32s(&f, "te_x.round"))
    );
}

#[test]
fn fouroversix_weight_stored_form_and_activation() {
    let f = fixture();
    let w = f32s(&f, "fos_w");
    let q = Nvfp4::quantize_with(&w, 40, 64, true, Fp4Recipe::FourOverSix);
    let want_scales = bytes(&f, "fos_w.scales");
    assert_eq!(codes(&q), bytes(&f, "fos_w.codes"));
    assert_eq!(q.scales, want_scales);
    assert_eq!(q.alpha.to_bits(), f32s(&f, "fos_w.dec")[0].to_bits());
    // Both rules are exercised: some blocks take the ×1.5 scale.
    let wb: Vec<f32> = w.clone();
    let amax = wb.iter().fold(0f32, |a, v| a.max(v.abs()));
    let picked4 = wb
        .chunks(16)
        .zip(&want_scales)
        .filter(|(b, s)| {
            let bmax = b.iter().fold(0f32, |a, v| a.max(v.abs()));
            let high = bmax / 6.0 * (1536.0 / amax);
            **s != longlive_core::quant::e4m3_satfinite(high)
        })
        .count();
    assert!(
        picked4 > 10 && picked4 < 150,
        "{picked4} blocks chose the 4 rule"
    );
    // The file the release saves loads to the same matrix.
    let stored = Nvfp4::from_fouroversix(
        &bytes(&f, "fos_w.values"),
        &bytes(&f, "fos_w.blocked"),
        f32s(&f, "fos_w.amax")[0],
        (40, 64),
        (128, 64),
        Fp4Recipe::FourOverSix,
    );
    assert_eq!(stored.packed, q.packed);
    assert_eq!(stored.scales, q.scales);
    assert_eq!(stored.alpha.to_bits(), q.alpha.to_bits());
    let x = f32s(&f, "fos_x");
    assert_eq!(
        bits(&Nvfp4::round_rows_with(&x, 64, Fp4Recipe::FourOverSix)),
        bits(&f32s(&f, "fos_x.round"))
    );
}

#[test]
fn kv_cache_block_quantize_and_dequantize() {
    let f = fixture();
    let kv = f32s(&f, "kv");
    let (c, s, amax) = kv4_quantize(&kv, 64);
    assert_eq!(c, bytes(&f, "kv.codes"));
    assert_eq!(s, bytes(&f, "kv.scales"));
    assert_eq!(amax.to_bits(), f32s(&f, "kv.amax")[0].to_bits());
    let deq: Vec<f32> = c
        .iter()
        .enumerate()
        .map(|(i, &code)| kv4_value(code, s[i / 16], amax))
        .collect();
    assert_eq!(bits(&deq), bits(&f32s(&f, "kv.deq")));
}

#[test]
fn stacked_parts_keep_their_tensor_scales() {
    let f = fixture();
    let w = f32s(&f, "te_w");
    let (a, b) = (&w[..16 * 64], &w[16 * 64..]);
    let qa = Nvfp4::quantize_with(a, 16, 64, true, Fp4Recipe::Te);
    let qb = Nvfp4::quantize_with(b, 32, 64, true, Fp4Recipe::Te);
    assert_ne!(qa.alpha, qb.alpha);
    let both = Nvfp4::concat(vec![qa.clone(), qb.clone()]).unwrap();
    assert_eq!(
        both.alpha_parts(),
        vec![(0, 16, qa.alpha), (16, 48, qb.alpha)]
    );
    let mut want = qa.dequantize();
    want.extend(qb.dequantize());
    assert_eq!(bits(&both.dequantize()), bits(&want));
    assert_eq!(
        bits(&both.rows(16, 48).dequantize()),
        bits(&qb.dequantize())
    );
    assert_eq!(both.rows(20, 30).alpha, qb.alpha);
}

/// A checkpoint shaped like the release's `model_4o6.pt` (torch.save'd
/// metadata, `model.` prefix, FourOverSix buffers with float8 scales, no
/// `weight`), through scripts/convert_longlive.py, loads as the matrix the
/// transcription quantized, under its Diffusers name.
#[test]
fn converted_release_checkpoint_loads_as_stored_nvfp4() {
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nvfp4_release/release_4o6.safetensors");
    let src = SafetensorsDir::open(&d).unwrap();
    let key = "blocks.0.attn1.to_q";
    assert!(src.has_linear(key));
    assert!(!src.contains(&format!("{key}.weight")));
    let Some(longlive_core::quant::Stored::Nvfp4(q)) = src.stored(key).unwrap() else {
        panic!("not stored NVFP4");
    };
    let f = fixture();
    let want = Nvfp4::quantize_with(&f32s(&f, "fos_w"), 40, 64, true, Fp4Recipe::FourOverSix);
    assert_eq!((q.rows, q.cols), (40, 64));
    assert_eq!(q.packed, want.packed);
    assert_eq!(q.scales, want.scales);
    assert_eq!(q.alpha.to_bits(), want.alpha.to_bits());
    assert_eq!(q.recipe, Fp4Recipe::FourOverSix);
    let bias = src.get(&format!("{key}.bias"), &[40]).unwrap();
    assert_eq!(bias[8], 1.0);
    assert!(src.stored("proj_out").unwrap().is_none());
}
