//! TriAttention's KV compression against the reference's own numbers
//! (`scripts/reference/make_triattention_fixture.py` runs
//! `LongLiveKVCompressor` as released on a tiny random cache): the raw
//! scores of the dynamic region, the kept rows and the compacted caches, for
//! the core oracles and for the CPU backend's ops.

use longlive_core::{
    Backend,
    triattn::{
        Budget, OffsetAgg, Pruning, TriConfig, TriScore, TriStats, gather_reference, omega,
        plan_keep, scores_reference,
    },
    weights::{SafetensorsDir, WeightSource},
};
use longlive_cpu::Cpu;

struct Geometry {
    layers: usize,
    heads: usize,
    head_dim: usize,
    grid_w: usize,
    tpf: usize,
    cap: usize,
    local_end: usize,
    global_end: usize,
    current_end_frame: usize,
    offset_max: usize,
}

fn fixture() -> (SafetensorsDir, Geometry, serde_json::Value) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/triattention_tiny.safetensors");
    let src = SafetensorsDir::open(&path).unwrap();
    let meta: serde_json::Value =
        serde_json::from_str(&src.metadata("geometry").expect("geometry metadata")).unwrap();
    let u = |k: &str| meta[k].as_u64().unwrap() as usize;
    let g = Geometry {
        layers: u("layers"),
        heads: u("heads"),
        head_dim: u("head_dim"),
        grid_w: u("grid_w"),
        tpf: u("grid_h") * u("grid_w"),
        cap: u("cap_frames") * u("grid_h") * u("grid_w"),
        local_end: u("local_end"),
        global_end: u("global_end"),
        current_end_frame: u("current_end_frame"),
        offset_max: u("offset_max_frames"),
    };
    let cases = meta["cases"].clone();
    (src, g, cases)
}

/// `[S, H, D]` rows of the fixture as the cache's `[H, cap, D]`.
fn head_major(rows: &[f32], s: usize, heads: usize, d: usize, cap: usize) -> Vec<f32> {
    let mut out = vec![0f32; heads * cap * d];
    for r in 0..s {
        for h in 0..heads {
            out[(h * cap + r) * d..][..d].copy_from_slice(&rows[(r * heads + h) * d..][..d]);
        }
    }
    out
}

fn config(case: &serde_json::Value, offset_max: usize) -> TriConfig {
    let s = |k: &str| case[k].as_str().unwrap();
    let u = |k: &str| case[k].as_u64().unwrap() as usize;
    TriConfig {
        budget_tokens: u("budget_tokens"),
        every_frames: 1,
        keep_last_frames: u("keep_last_frames"),
        pruning: match s("pruning_mode") {
            "layer_perhead" => Pruning::LayerPerHead,
            "perhead" => Pruning::PerHead {
                layer_max: s("perhead_layer_aggregation") == "max",
            },
            other => panic!("pruning {other}"),
        },
        offsets: match s("score_aggregation") {
            "mean" => OffsetAgg::Mean,
            "max" => OffsetAgg::Max,
            other => panic!("aggregation {other}"),
        },
        offset_max_frames: offset_max,
        normalize: true,
    }
}

fn max_rel(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-6);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0f32, f32::max)
}

#[test]
fn scores_keep_and_compaction_match_the_released_compressor() {
    let (src, g, cases) = fixture();
    let (l, h, d, freq) = (g.layers, g.heads, g.head_dim, g.head_dim / 2);
    let shape = [l, h, freq];
    let stats = TriStats {
        layers: l,
        heads: h,
        freq,
        q_re: src.get("stats.q_mean_real", &shape).unwrap(),
        q_im: src.get("stats.q_mean_imag", &shape).unwrap(),
        q_abs: src.get("stats.q_abs_mean", &shape).unwrap(),
    };
    let table = stats.table();
    let om = omega(d, 10000.0);
    let s = g.local_end;
    let ks: Vec<Vec<f32>> = (0..l)
        .map(|li| {
            head_major(
                &src.get(&format!("cache.k.{li}"), &[s, h, d]).unwrap(),
                s,
                h,
                d,
                g.cap,
            )
        })
        .collect();
    let vs: Vec<Vec<f32>> = (0..l)
        .map(|li| {
            head_major(
                &src.get(&format!("cache.v.{li}"), &[s, h, d]).unwrap(),
                s,
                h,
                d,
                g.cap,
            )
        })
        .collect();
    let cpu = Cpu;
    let mut checked = 0;
    for (name, case) in cases.as_object().unwrap() {
        let cfg = config(case, g.offset_max);
        let sink_tokens = case["sink_size"].as_u64().unwrap() as usize * g.tpf;
        let b = Budget::new(&cfg, s, sink_tokens, g.tpf);
        assert_eq!(
            b.dynamic_len,
            case["dynamic_len"].as_u64().unwrap() as usize,
            "{name}"
        );
        assert_eq!(
            b.new_len,
            case["new_len"].as_u64().unwrap() as usize,
            "{name}"
        );
        let t = b.dynamic_len;
        let sc = TriScore {
            tpf: g.tpf,
            grid_w: g.grid_w,
            pos0: g.global_end - s + sink_tokens,
            current_end_frame: g.current_end_frame,
            offsets: cfg.offset_count(),
            agg_max: cfg.offsets == OffsetAgg::Max,
        };
        let want_scores = src.get(&format!("{name}.scores"), &[l, h, t]).unwrap();
        let mut scores = Vec::new();
        for li in 0..l {
            let k = &ks[li];
            scores.extend(scores_reference(
                |hh, r, c| k[(hh * g.cap + sink_tokens + r) * d + c],
                h,
                t,
                d,
                &table[li * stats.layer_table_len()..][..stats.layer_table_len()],
                &om,
                &sc,
            ));
        }
        let err = max_rel(&scores, &want_scores);
        assert!(err < 2e-5, "{name}: scores {err:e} off the reference");

        let keep = plan_keep(&cfg, &b, &scores, l, h, s);
        let want_keep: Vec<u32> = src
            .get(&format!("{name}.keep"), &[l, h, b.new_len])
            .unwrap()
            .iter()
            .map(|x| *x as u32)
            .collect();
        for li in 0..l {
            let kl = &keep[li.min(keep.len() - 1)];
            assert_eq!(
                kl,
                &want_keep[li * h * b.new_len..][..h * b.new_len],
                "{name}: layer {li} keep"
            );
            for (bufs, what) in [(&ks, "k"), (&vs, "v")] {
                let got = gather_reference(&bufs[li], h, g.cap, d, kl, b.new_len);
                let want = head_major(
                    &src.get(&format!("{name}.{what}.{li}"), &[b.new_len, h, d])
                        .unwrap(),
                    b.new_len,
                    h,
                    d,
                    g.cap,
                );
                for hh in 0..h {
                    let rows = (hh * g.cap) * d..(hh * g.cap + b.new_len) * d;
                    assert_eq!(
                        got[rows.clone()],
                        want[rows],
                        "{name}: {what} layer {li} head {hh}"
                    );
                }
            }
        }

        // The CPU backend's ops on a cache filled through kv_store.
        let stats_buf = cpu.upload_table(&table);
        let om_buf = cpu.upload_table(&om);
        let out = cpu.alloc_words(l * h * t);
        let mut caches = Vec::new();
        for li in 0..l {
            let rows: Vec<f32> = (0..h)
                .flat_map(|hh| ks[li][hh * g.cap * d..][..s * d].to_vec())
                .collect();
            let kc = cpu.alloc_kv(h * g.cap * d, false);
            cpu.kv_store(&cpu.upload(&rows), s, 0, s, h, d, &kc, 0, g.cap, false);
            cpu.kv_tri_scores(
                &kc,
                h,
                g.cap,
                d,
                false,
                sink_tokens,
                t,
                &stats_buf,
                li * stats.layer_table_len(),
                &om_buf,
                &sc,
                &out,
                li * h * t,
            );
            caches.push(kc);
        }
        let dev_scores = cpu.download(&out);
        assert_eq!(dev_scores, scores, "{name}: the CPU op is the oracle");
        for li in 0..l {
            let kl = &keep[li.min(keep.len() - 1)];
            let kb = cpu.upload_words(kl);
            let dst = cpu.alloc_kv(h * g.cap * d, false);
            cpu.kv_gather(&caches[li], h, g.cap, d, false, &kb, 0, b.new_len, &dst);
            let got = cpu.download(&dst);
            let want = gather_reference(&ks[li], h, g.cap, d, kl, b.new_len);
            for hh in 0..h {
                let rows = (hh * g.cap) * d..(hh * g.cap + b.new_len) * d;
                assert_eq!(
                    got[rows.clone()],
                    want[rows],
                    "{name}: gather layer {li} head {hh}"
                );
            }
        }
        checked += 1;
    }
    assert_eq!(checked, 4);
}
