//! The device UniPC (`longlive_core::unipc`) against the release's
//! `FlowUniPCMultistepScheduler` (scripts/reference/make_unipc_fixture.py):
//! the same flows in, the same samples out after every step, including the
//! I2V clamp of the first element between steps.

use longlive_core::{
    Backend,
    unipc::{UniPc, UniPcSchedule},
    weights::{SafetensorsDir, WeightSource},
};
use longlive_cpu::Cpu;

#[test]
fn unipc_matches_the_release_scheduler() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/unipc.safetensors");
    let src = SafetensorsDir::open(&path).unwrap();
    let be = Cpu;
    let n = 16;
    let mut worst = 0f32;
    for k in 0.. {
        if !src.contains(&format!("case{k}.meta")) {
            assert!(k >= 5, "fixture has {k} cases");
            break;
        }
        let meta = src.get(&format!("case{k}.meta"), &[4]).unwrap();
        let (steps, shift, clamp, image) =
            (meta[0] as usize, meta[1] as f64, meta[2] != 0.0, meta[3]);
        let sched = UniPcSchedule::new(steps, shift);
        let want_ts = src.get(&format!("case{k}.timesteps"), &[steps]).unwrap();
        let want_sig = src.get(&format!("case{k}.sigmas"), &[steps + 1]).unwrap();
        assert_eq!(sched.timesteps, want_ts, "case {k} timesteps");
        for (a, b) in sched.sigmas.iter().zip(&want_sig) {
            assert!(
                (a - b).abs() <= 1e-7,
                "case {k} sigmas {:?} vs {want_sig:?}",
                sched.sigmas
            );
        }
        let flows = src.get(&format!("case{k}.flows"), &[steps, n]).unwrap();
        let want = src.get(&format!("case{k}.samples"), &[steps, n]).unwrap();
        let x = be.upload(&src.get(&format!("case{k}.x"), &[n]).unwrap());
        let img = be.upload(&[image]);
        let mut u = UniPc::new(&be, sched, n);
        for i in 0..steps {
            if clamp {
                be.copy(&img, 0, &x, 0, 1);
            }
            let f = be.upload(&flows[i * n..][..n]);
            u.step(&be, &f, &x);
            if clamp {
                be.copy(&img, 0, &x, 0, 1);
            }
            let got = be.download(&x);
            let w = &want[i * n..][..n];
            let scale = w.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            let err = got
                .iter()
                .zip(w)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
                / scale;
            eprintln!(
                "case {k} ({steps} steps, shift {shift}, clamp {clamp}) step {i}: rel {err:e}"
            );
            worst = worst.max(err);
        }
        assert!(u.done());
    }
    assert!(
        worst < 2e-5,
        "UniPC differs from the release scheduler: rel {worst:e}"
    );
}
