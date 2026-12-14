//! `longlive serve --synthetic`: the studio engine over HTTP on the tiny
//! models with the CPU backend: a story, a live switch, a cut with anchor
//! recall, extend, stop, the frame bundles and the CSRF guard.

use serde_json::{Value, json};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Engine {
    child: Child,
    url: String,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start(variant: &str) -> Engine {
    start_with(variant, &[])
}

fn start_with(variant: &str, extra: &[&str]) -> Engine {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr = format!("127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_longlive"))
        .args([
            "serve",
            "--synthetic",
            "--backend",
            "cpu",
            "--variant",
            variant,
        ])
        .args(["--addr", &addr, "--max-seconds", "40"])
        .args(extra)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("run longlive serve");
    let e = Engine {
        child,
        url: format!("http://{addr}"),
    };
    let t = Instant::now();
    loop {
        if let Ok(r) = ureq::get(&format!("{}/api/info", e.url)).call() {
            let v: Value = serde_json::from_str(&r.into_string().unwrap()).unwrap();
            if v["ready"] == json!(true) {
                return e;
            }
        }
        assert!(
            t.elapsed() < Duration::from_secs(60),
            "engine never got ready"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

impl Engine {
    fn get(&self, path: &str) -> Value {
        ureq::get(&format!("{}{path}", self.url))
            .call()
            .unwrap()
            .into_string()
            .map(|s| serde_json::from_str(&s).unwrap())
            .unwrap()
    }

    fn post(&self, path: &str, body: Value) -> Result<Value, (u16, Value)> {
        match ureq::post(&format!("{}{path}", self.url))
            .set("Content-Type", "application/json")
            .send_string(&body.to_string())
        {
            Ok(r) => Ok(serde_json::from_str(&r.into_string().unwrap()).unwrap()),
            Err(ureq::Error::Status(code, r)) => Err((
                code,
                serde_json::from_str(&r.into_string().unwrap()).unwrap(),
            )),
            Err(e) => panic!("{e}"),
        }
    }

    fn wait(&self, id: u64, stage: &str) -> Value {
        let t = Instant::now();
        loop {
            let v = self.get(&format!("/api/jobs/{id}"));
            if v["stage"] == json!(stage) {
                return v;
            }
            assert!(
                !matches!(v["stage"].as_str(), Some("failed")),
                "job failed: {v}"
            );
            assert!(t.elapsed() < Duration::from_secs(120), "stuck: {v}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Every frame from the bundles, each checked to be a JPEG.
    fn frames(&self, id: u64) -> usize {
        let mut n = 0;
        loop {
            let mut b = Vec::new();
            std::io::Read::read_to_end(
                &mut ureq::get(&format!("{}/api/jobs/{id}/frames?from={n}", self.url))
                    .call()
                    .unwrap()
                    .into_reader(),
                &mut b,
            )
            .unwrap();
            let count = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
            if count == 0 {
                return n;
            }
            let mut at = 4;
            for _ in 0..count {
                let len = u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
                assert_eq!(&b[at + 4..at + 6], &[0xff, 0xd8], "not a JPEG");
                at += 4 + len;
            }
            assert_eq!(at, b.len());
            n += count;
        }
    }
}

#[test]
fn longlive_streams_switches_and_stops() {
    let e = start("longlive");
    let info = e.get("/api/info");
    assert_eq!(info["switch"], "recache");
    assert_eq!(info["cuts"], false);
    // A two-shot story: the second shot is a recache switch (Wan 2.1).
    let j = e
        .post(
            "/api/generate",
            json!({"shots": [{"prompt": "a fox", "seconds": 1.5}, {"prompt": "a city", "seconds": 1.5}], "seed": 3}),
        )
        .unwrap();
    let id = j["id"].as_u64().unwrap();
    let v = e.wait(id, "done");
    let kinds: Vec<&str> = v["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["start", "switch"]);
    // 2 + 2 blocks of 12 frames; the first chunk is 9.
    assert_eq!(v["frames"], 9 + 3 * 12);
    assert_eq!(e.frames(id), 45);
    assert!(v["first_frame_s"].as_f64().unwrap() > 0.0);
    // Finished jobs refuse control.
    assert_eq!(
        e.post(&format!("/api/jobs/{id}/stop"), json!({}))
            .unwrap_err()
            .0,
        409
    );

    // A long job: switch live, extend, then stop.
    let id = e
        .post("/api/generate", json!({"prompt": "a fox", "seconds": 30}))
        .unwrap()["id"]
        .as_u64()
        .unwrap();
    // A switch that is ready before the first block simply starts with it,
    // so switch once the video is playing.
    let t = Instant::now();
    while e.get(&format!("/api/jobs/{id}"))["blocks_done"] == json!(0) {
        assert!(t.elapsed() < Duration::from_secs(60), "never started");
        std::thread::sleep(Duration::from_millis(20));
    }
    e.post(
        &format!("/api/jobs/{id}/prompt"),
        json!({"prompt": "a lighthouse"}),
    )
    .unwrap();
    let t = Instant::now();
    let v = loop {
        let v = e.get(&format!("/api/jobs/{id}"));
        if v["events"].as_array().unwrap().len() >= 2 {
            break v;
        }
        assert!(t.elapsed() < Duration::from_secs(60), "no switch: {v}");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(v["events"][1]["kind"], "switch");
    assert_eq!(v["events"][1]["prompt"], "a lighthouse");
    assert_eq!(v["prompt"], "a lighthouse");
    let r = e
        .post(&format!("/api/jobs/{id}/extend"), json!({"seconds": 3}))
        .unwrap();
    assert_eq!(r["blocks"], 40 + 4);
    // The engine stops at 40 s.
    let r = e
        .post(&format!("/api/jobs/{id}/extend"), json!({"seconds": 30}))
        .unwrap();
    assert_eq!(r["blocks"], 53);
    e.post(&format!("/api/jobs/{id}/stop"), json!({})).unwrap();
    let v = e.wait(id, "stopped");
    assert!(v["blocks_done"].as_u64().unwrap() < 53);

    // The CSRF guard: JSON only, and no foreign origin.
    let r = ureq::post(&format!("{}/api/generate", e.url))
        .set("Content-Type", "text/plain")
        .send_string(r#"{"prompt": "x"}"#);
    assert!(matches!(r, Err(ureq::Error::Status(403, _))));
    let r = ureq::post(&format!("{}/api/generate", e.url))
        .set("Origin", "https://example.com")
        .set("Content-Type", "application/json")
        .send_string(r#"{"prompt": "x"}"#);
    assert!(matches!(r, Err(ureq::Error::Status(403, _))));
    // Refusals carry a reason.
    let (code, v) = e
        .post(
            "/api/generate",
            json!({"shots": [{"prompt": "x"}, {"prompt": "y", "recall": 0}]}),
        )
        .unwrap_err();
    assert_eq!(code, 400);
    assert!(v["error"].as_str().unwrap().contains("memory"));
}

/// `longlive-tri` serves LongLive 1.0 with the compressed window, and says
/// so in `/api/info`; the plain variant reports no compression.
#[test]
fn longlive_tri_serves_a_compressed_window() {
    let e = start("longlive-tri");
    let info = e.get("/api/info");
    assert_eq!(info["variant"], "LongliveTri");
    assert_eq!(info["label"], "LongLive 1.0 · TriAttention");
    assert_eq!(info["switch"], "recache");
    let kv = &info["kv_compress"];
    let (budget, window) = (
        kv["budget_tokens"].as_u64().unwrap(),
        kv["window_tokens"].as_u64().unwrap(),
    );
    assert!(budget > 0 && budget * 2 == window, "{kv}");
    assert_eq!(kv["every_frames"], 3);
    let id = e
        .post(
            "/api/generate",
            json!({"shots": [{"prompt": "a fox", "seconds": 1.5}, {"prompt": "a city", "seconds": 1.5}], "seed": 3}),
        )
        .unwrap()["id"]
        .as_u64()
        .unwrap();
    let v = e.wait(id, "done");
    assert_eq!(v["frames"], 9 + 3 * 12);
    drop(e);
    let plain = start("longlive");
    assert_eq!(plain.get("/api/info")["kv_compress"], Value::Null);
}

#[test]
fn longlive2_cuts_with_anchor_memory() {
    let e = start("longlive2");
    let info = e.get("/api/info");
    assert_eq!(
        (info["cuts"].clone(), info["memory"].clone()),
        (json!(true), json!(true))
    );
    let id = e
        .post(
            "/api/generate",
            json!({"shots": [
                {"prompt": "a fox", "seconds": 2.7},
                {"prompt": "a city", "seconds": 1.3},
                {"prompt": "a fox again", "seconds": 1.3, "cut": false},
                {"prompt": "a city again", "seconds": 1.3, "recall": 1}
            ], "seed": 1}),
        )
        .unwrap()["id"]
        .as_u64()
        .unwrap();
    let v = e.wait(id, "done");
    let kinds: Vec<&str> = v["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap())
        .collect();
    // A plain cut keeps the cache; the third shot only switches; the
    // fourth cuts back to the city with the first block of the video and of
    // the city shot refilled.
    assert_eq!(kinds, ["start", "cut", "switch", "cut", "memory"]);
    let memory = v["events"].as_array().unwrap().last().unwrap();
    assert_eq!(memory["shots"], json!([0, 1]));
    assert_eq!(v["shots"][3]["recall"], 1);
    assert_eq!(v["blocks_done"], 5);
    assert_eq!(e.frames(id), v["frames"].as_u64().unwrap() as usize);
}

/// `--decoder vae`: the engine decodes each block with the (tiny) Wan VAE,
/// in order, `4 · 8 − 3` frames for the first 8-frame block and 32 after.
#[test]
fn wan_vae_decoder_on_the_engine() {
    let e = start_with("longlive2", &["--decoder", "vae"]);
    assert_eq!(e.get("/api/info")["decoder"], "vae");
    let id = e
        .post(
            "/api/generate",
            json!({"shots": [{"prompt": "a fox", "seconds": 2.0}], "seed": 1}),
        )
        .unwrap()["id"]
        .as_u64()
        .unwrap();
    let v = e.wait(id, "done");
    let blocks = v["blocks_done"].as_u64().unwrap() as usize;
    assert!(blocks >= 1, "{v}");
    assert_eq!(v["frames"].as_u64().unwrap() as usize, 32 * blocks - 3);
    assert_eq!(e.frames(id), 32 * blocks - 3);
}

/// A production: shots arrive while it streams, it waits at the end of its
/// queue, unstarted shots can be replaced, a later shot recalls an earlier
/// one, and it finishes only after `/end`.
#[test]
fn production_takes_shots_waits_and_ends() {
    let e = start("longlive2");
    let id = e
        .post(
            "/api/generate",
            json!({"production": true, "shots": [{"prompt": "a fox in a forest", "seconds": 1.5}], "seed": 5}),
        )
        .unwrap()["id"]
        .as_u64()
        .unwrap();
    // It runs out of shots and waits instead of finishing.
    let t = Instant::now();
    let v = loop {
        let v = e.get(&format!("/api/jobs/{id}"));
        if v["waiting"] == json!(true) {
            break v;
        }
        assert_ne!(v["stage"], "done", "a production finished on its own");
        assert!(t.elapsed() < Duration::from_secs(120), "never waited: {v}");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(v["stage"], "streaming");
    assert_eq!(v["shots_started"], 1);
    // Shot 1 has started: it cannot be replaced.
    let (code, _) = e
        .post(
            &format!("/api/jobs/{id}/shots"),
            json!({"from": 0, "shots": [{"prompt": "x"}]}),
        )
        .unwrap_err();
    assert_eq!(code, 409);
    // Live controls of a plain job are refused.
    assert_eq!(
        e.post(&format!("/api/jobs/{id}/prompt"), json!({"prompt": "y"}))
            .unwrap_err()
            .0,
        409
    );
    // Append two shots, then replace the second before it starts with one
    // that cuts back to the forest.
    let r = e
        .post(
            &format!("/api/jobs/{id}/shots"),
            json!({"shots": [
                {"prompt": "a cabin at night", "seconds": 1.5},
                {"prompt": "a placeholder", "seconds": 1.5}
            ]}),
        )
        .unwrap();
    assert_eq!(r["first"], 1);
    assert_eq!(r["shots"], 3);
    let r = e.post(
        &format!("/api/jobs/{id}/shots"),
        json!({"from": 2, "shots": [{"prompt": "the fox returns to the forest", "seconds": 1.5, "recall": 0}]}),
    );
    // The engine may already be on shot 3 on a fast machine; then it is a 409.
    let replaced = match r {
        Ok(r) => {
            assert_eq!(r["shots"], 3);
            true
        }
        Err((409, _)) => false,
        Err(other) => panic!("{other:?}"),
    };
    // A recall must point back.
    assert_eq!(
        e.post(
            &format!("/api/jobs/{id}/shots"),
            json!({"shots": [{"prompt": "z", "recall": 9}]}),
        )
        .unwrap_err()
        .0,
        400
    );
    e.post(&format!("/api/jobs/{id}/end"), json!({})).unwrap();
    let v = e.wait(id, "done");
    let ev = v["events"].as_array().unwrap();
    let kinds: Vec<&str> = ev.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds[0], "start");
    assert!(kinds.contains(&"waiting"));
    let cuts: Vec<u64> = ev
        .iter()
        .filter(|e| e["kind"] == "cut")
        .map(|e| e["shot"].as_u64().unwrap())
        .collect();
    assert_eq!(cuts, [1, 2]);
    if replaced {
        assert!(kinds.contains(&"memory"), "{kinds:?}");
        assert_eq!(v["shots"][2]["prompt"], "the fox returns to the forest");
    }
    assert_eq!(v["shots_started"], 3);
    assert_eq!(v["blocks_done"], v["blocks"]);
    assert_eq!(e.frames(id) as u64, v["frames"].as_u64().unwrap());
    // An ended production takes no more shots.
    assert_eq!(
        e.post(
            &format!("/api/jobs/{id}/shots"),
            json!({"shots": [{"prompt": "late"}]}),
        )
        .unwrap_err()
        .0,
        409
    );
}

/// A small PNG as the request carries it (base64).
fn png_b64(seed: u8, w: u32, h: u32) -> String {
    use base64::Engine as _;
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([(x as u8).wrapping_mul(seed), (y as u8) ^ seed, seed])
    });
    let mut bytes = std::io::Cursor::new(Vec::new());
    img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
    base64::engine::general_purpose::STANDARD.encode(bytes.into_inner())
}

/// Memory pictures (Agentic LongLive) on a LongLive 2.0 production: `G` and
/// an `M` are VAE-encoded once and written through the K/V chain before the
/// shot; a later shot recalls the `M` by key; the chain's events say what
/// was written and loaded. The 1.0 variant and ill-formed requests are
/// refused up front.
#[test]
fn production_starts_shots_from_memory_pictures() {
    let e = start("longlive2");
    let info = e.get("/api/info");
    assert_eq!(info["pictures"], json!(true), "{info}");
    assert!(info["max_body_bytes"].as_u64().unwrap() >= 32 << 20);
    let g = json!({"key": "g-1", "image": png_b64(3, 40, 24), "text": "Mara and her lantern"});
    let m1 = json!({"key": "m-1", "image": png_b64(7, 64, 32), "text": "the lighthouse stairs", "watermark": 0});
    let id = e
        .post(
            "/api/generate",
            json!({"production": true, "seed": 5, "shots": [
                {"prompt": "Mara climbs the stairs", "seconds": 1.5, "memory": {"g": g, "m": [m1], "route": "keep"}}
            ]}),
        )
        .unwrap()["id"]
        .as_u64()
        .unwrap();
    // Known keys come without their image; a new place drops the Ms; a
    // recall names an M an earlier shot gave.
    let m2 = json!({"key": "m-2", "image": png_b64(9, 48, 48), "text": "the black sand cove", "watermark": 1});
    let r = e
        .post(
            &format!("/api/jobs/{id}/shots"),
            json!({"shots": [
                {"prompt": "Mara walks the cove", "seconds": 1.5, "memory": {"g": {"key": "g-1"}, "m": [{"key": "m-1"}, m2], "route": "drop"}},
                {"prompt": "Mara is back on the stairs", "seconds": 1.5, "memory": {"g": {"key": "g-1"}, "m": [{"key": "m-2"}], "route": "recall", "recall": "m-1"}}
            ]}),
        )
        .unwrap();
    assert_eq!(r["shots"], 3);
    // Refused: pictures with an anchor recall, without a cut, an unknown
    // recall, a picture without its image.
    for (shot, why) in [
        (
            json!({"prompt": "x", "recall": 0, "memory": {"g": {"key": "g-1"}}}),
            "anchor recall",
        ),
        (
            json!({"prompt": "x", "cut": false, "memory": {"g": {"key": "g-1"}}}),
            "no cut",
        ),
        (
            json!({"prompt": "x", "memory": {"g": {"key": "g-1"}, "route": "recall", "recall": "m-9"}}),
            "unknown recall",
        ),
        (
            json!({"prompt": "x", "memory": {"g": {"key": "g-new", "text": "t"}}}),
            "no image",
        ),
        (
            json!({"prompt": "x", "memory": {"g": {"key": "g-2", "image": "not base64!", "text": "t"}}}),
            "bad base64",
        ),
    ] {
        let (code, v) = e
            .post(&format!("/api/jobs/{id}/shots"), json!({"shots": [shot]}))
            .unwrap_err();
        assert_eq!(code, 400, "{why}: {v}");
    }
    e.post(&format!("/api/jobs/{id}/end"), json!({})).unwrap();
    let v = e.wait(id, "done");
    let ev = v["events"].as_array().unwrap();
    let pics: Vec<&Value> = ev.iter().filter(|e| e["kind"] == "pictures").collect();
    assert_eq!(pics.len(), 3, "{ev:?}");
    // Shot 1: G written at 0 (a restart), M1 after it, the video a block later.
    assert_eq!(pics[0]["route"], "keep");
    assert_eq!(pics[0]["restart"], json!(true));
    assert_eq!(pics[0]["written"], json!([0]));
    assert_eq!(pics[0]["blocks"], 2);
    assert_eq!(pics[0]["video_start"], 16);
    // Shot 2: M2 written (the chain goes on), only G loaded.
    assert_eq!(pics[1]["route"], "drop");
    assert_eq!(pics[1]["written"], json!([1]));
    assert_eq!(pics[1]["blocks"], 1);
    assert_eq!(pics[1]["video_start"], 8);
    // Shot 3: back to M1's place: [G, M1 rewritten at F], nothing new written.
    assert_eq!(pics[2]["route"], "recall");
    assert_eq!(pics[2]["written"], json!([]));
    assert_eq!(pics[2]["blocks"], 2);
    assert_eq!(pics[2]["video_start"], 16);
    assert!(pics[2]["note"].is_null(), "{}", pics[2]);
    let kinds: Vec<&str> = ev.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(
        kinds.iter().filter(|k| **k == "cut").count(),
        2,
        "{kinds:?}"
    );
    assert_eq!(v["shots"][2]["memory"]["recall"], "m-1");
    assert_eq!(v["shots"][2]["memory"]["m"], json!(["m-2"]));
    assert_eq!(v["blocks_done"], v["blocks"]);
    assert_eq!(e.frames(id) as u64, v["frames"].as_u64().unwrap());

    // LongLive 1.0 has no cuts, hence no memory pictures.
    let e1 = start("longlive");
    assert_eq!(e1.get("/api/info")["pictures"], json!(false));
    let (code, v) = e1
        .post(
            "/api/generate",
            json!({"shots": [{"prompt": "x", "memory": {"g": {"key": "g", "image": png_b64(1, 8, 8), "text": "t"}}}]}),
        )
        .unwrap_err();
    assert_eq!(code, 400, "{v}");
}

/// A job with `frames` and `y4m` is `longlive long --frames` from the resident engine: the
/// same frames, lossless, in a file under `--out-dir`, for a supervisor that used to run one
/// `long` (and one model load) per clip.
#[test]
fn a_job_writes_the_y4m_long_would_have() {
    let dir = std::env::temp_dir().join(format!("longlive-serve-y4m-{}", std::process::id()));
    let out = dir.join("out");
    std::fs::create_dir_all(&dir).unwrap();
    for variant in ["longlive", "longlive2"] {
        let e = start_with(variant, &["--out-dir", out.to_str().unwrap()]);
        let info = e.get("/api/info");
        assert_eq!(info["y4m"], json!(true), "{info}");
        let per = info["frames_per_block"].as_u64().unwrap();
        let frames = 3 * per - 3;
        let name = format!("{variant}/job-1/out.y4m");
        let id = e
            .post(
                "/api/generate",
                json!({"prompt": "a fox in the snow", "frames": frames, "seed": 7, "y4m": name}),
            )
            .unwrap()["id"]
            .as_u64()
            .unwrap();
        let st = e.wait(id, "done");
        assert_eq!(
            (st["frames"].as_u64(), st["blocks"].as_u64()),
            (Some(frames), Some(3)),
            "{st}"
        );
        let served = std::fs::read(out.join(&name)).unwrap();
        assert_eq!(
            served.windows(6).filter(|w| w == b"FRAME\n").count() as u64,
            frames
        );

        // The same clip from `long`.
        let long = dir.join(format!("{variant}-long.y4m"));
        let o = Command::new(env!("CARGO_BIN_EXE_longlive"))
            .args([
                "long",
                "--synthetic",
                "--backend",
                "cpu",
                "--variant",
                variant,
            ])
            .args([
                "--prompt",
                "a fox in the snow",
                "--seed",
                "7",
                "--frames",
                &frames.to_string(),
            ])
            .arg("--out")
            .arg(&long)
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        assert!(
            served == std::fs::read(&long).unwrap(),
            "{variant}: serve's Y4M differs from long's"
        );

        // A second clip on the same engine: nothing carried over from the first.
        let id = e
            .post("/api/generate", json!({"prompt": "a fox in the snow", "frames": frames, "seed": 7, "y4m": "again.y4m"}))
            .unwrap()["id"]
            .as_u64()
            .unwrap();
        e.wait(id, "done");
        assert!(
            served == std::fs::read(out.join("again.y4m")).unwrap(),
            "{variant}: the second clip differs"
        );

        // Refused: off the frame grid, outside the directory, with seconds.
        for body in [
            json!({"prompt": "a", "frames": frames + 1}),
            json!({"prompt": "a", "frames": frames, "seconds": 5}),
            json!({"prompt": "a", "y4m": "../x.y4m"}),
            json!({"prompt": "a", "y4m": "/tmp/x.y4m"}),
        ] {
            assert_eq!(
                e.post("/api/generate", body.clone()).unwrap_err().0,
                400,
                "{body}"
            );
        }
    }
    // Without --out-dir a job cannot name a file.
    let e = start("longlive");
    assert_eq!(e.get("/api/info")["y4m"], json!(false));
    assert_eq!(
        e.post("/api/generate", json!({"prompt": "a", "y4m": "x.y4m"}))
            .unwrap_err()
            .0,
        400
    );
    let _ = std::fs::remove_dir_all(&dir);
}
