//! `longlive_core::lora` against LongLive-Plug's own `scripts/merge_lora.py`
//! on a tiny native-named DiT: released PEFT keys (`base_model.model.`,
//! native Wan module names, `.default`), two adapters at 1.0 / 0.5 with
//! alpha = rank. scripts/reference/make_plug_merge_fixture.py.

use longlive_core::{
    lora::{Adapter, Merged},
    weights::{SafetensorsDir, WeightSource},
};
use std::collections::HashSet;

#[test]
fn merge_matches_longlive_plug() {
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/plug_merge");
    let base = SafetensorsDir::open(&d.join("base.safetensors")).unwrap();
    let want = SafetensorsDir::open(&d.join("expected.safetensors")).unwrap();
    let names: Vec<String> = base.names().map(str::to_string).collect();
    let mut shapes = Vec::new();
    let mut linears = HashSet::new();
    for n in &names {
        let (_, shape, _) = base.raw(n).unwrap();
        if shape.len() == 2 {
            linears.insert(n.trim_end_matches(".weight").to_string());
        }
        shapes.push((n.clone(), shape));
    }
    let adapters = vec![
        Adapter::open(&d.join("few_step.safetensors"), None, None, 1.0).unwrap(),
        Adapter::open(&d.join("cfg.safetensors"), None, None, 0.5).unwrap(),
    ];
    assert_eq!(adapters[0].modules().len(), linears.len());
    let merged = Merged::new(base, adapters, &linears).unwrap();
    let mut worst = 0f32;
    for (n, shape) in shapes {
        let got = merged.get(&n, &shape).unwrap();
        let exp = want.get(&n, &shape).unwrap();
        let err = got
            .iter()
            .zip(&exp)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        worst = worst.max(err);
    }
    assert!(worst < 1e-5, "merge differs from merge_lora.py: {worst:e}");
}
