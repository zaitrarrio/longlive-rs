//! `longlive check`'s suite on the TPU backend's programs.
//!
//! - `LONGLIVE_PJRT_PLUGIN=/path/libtpu.so` (or any PJRT plugin): through the
//!   PJRT C API, the way `longlive check --backend tpu` runs.
//! - `LONGLIVE_TPU_BRIDGE_PYTHON=/path/python` (with `pip install "jax[cpu]"`):
//!   the same programs compiled by jaxlib's CPU client
//!   (`scripts/reference/jax_bridge.py`), bf16 and f32 activations.
//!
//! Neither set: skipped (printed).

use longlive_tpu::Tpu;
use std::path::Path;

fn run(be: &Tpu, tol: f32) {
    let res = longlive_model::check::run_all(be, tol);
    let bad: Vec<_> = res.iter().filter(|r| !r.ok).collect();
    for r in &res {
        eprintln!(
            "{:<56} rel {:.2e}  {}",
            r.name,
            r.rel_err,
            if r.ok { "ok" } else { "FAIL" }
        );
    }
    if let Some(rep) = longlive_core::backend::Backend::profile_report(be) {
        eprintln!("{rep}");
    }
    assert!(
        bad.is_empty(),
        "{} of {} checks failed at {tol:e}: {:?}",
        bad.len(),
        res.len(),
        bad.iter().map(|r| &r.name).collect::<Vec<_>>()
    );
    eprintln!("all {} checks pass at {tol:e}", res.len());
}

fn script() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/reference/jax_bridge.py")
}

#[test]
fn bridge_bf16() {
    let Some(py) = std::env::var_os("LONGLIVE_TPU_BRIDGE_PYTHON") else {
        eprintln!("skipped: LONGLIVE_TPU_BRIDGE_PYTHON not set");
        return;
    };
    let be = Tpu::with_bridge(Path::new(&py), &script(), false).unwrap();
    run(&be, 3e-2);
}

#[test]
fn bridge_f32() {
    let Some(py) = std::env::var_os("LONGLIVE_TPU_BRIDGE_PYTHON") else {
        eprintln!("skipped: LONGLIVE_TPU_BRIDGE_PYTHON not set");
        return;
    };
    let be = Tpu::with_bridge(Path::new(&py), &script(), true).unwrap();
    run(&be, 2e-3);
}

#[test]
fn pjrt_plugin() {
    if std::env::var_os("LONGLIVE_PJRT_PLUGIN").is_none() {
        eprintln!("skipped: LONGLIVE_PJRT_PLUGIN not set");
        return;
    }
    let be = Tpu::new().unwrap();
    let tol = if be.f32_activations() { 2e-3 } else { 3e-2 };
    run(&be, tol);
}
