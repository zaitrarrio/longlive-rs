//! Restricted RunPod adapter for the LongLive 2.0 WebGPU worker image.
//! The authenticated gateway resolves text to the shared Wan UMT5-XXL embedding.
//! Only standard base64 of BF16 EMB1 v1 and bounded numeric parameters cross
//! this boundary. The generic CLI worker's args, outputs and staging are absent.

#[path = "gia-weights.rs"]
mod weights;

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MAX_RAW: usize = 14 + 512 * 4096 * 2;
const VIDEO_LIMIT: u64 = 4_500_000;
const FPS: u32 = 24;

struct Request {
    width: u32,
    height: u32,
    frames: u32,
    seed: u32,
    embeds: Vec<u8>,
}

// Construct the minimal safetensors container expected by gallery::load_embeds.
// This preserves the little-endian BF16 payload and lets the model pad the rows.
fn convert(wire: &[u8]) -> Result<Vec<u8>> {
    ensure!(wire.len() >= 14 && wire.starts_with(b"EMB1\x01\x01"), "expected EMB1 v1 BF16");
    let tokens = u32::from_be_bytes(wire[6..10].try_into()?) as usize;
    let dim = u32::from_be_bytes(wire[10..14].try_into()?);
    ensure!((1..=512).contains(&tokens) && dim == 4096, "bad Wan shape");
    let raw = &wire[14..];
    ensure!(raw.len() == tokens * 8192, "incorrect embedding length");
    ensure!(raw.chunks_exact(2).all(|x| u16::from_le_bytes([x[0], x[1]]) & 0x7f80 != 0x7f80),
            "nonfinite embedding");
    let mut header = serde_json::to_vec(&json!({
        "prompt_embeds":{"shape":[tokens,4096],"dtype":"BF16","data_offsets":[0,raw.len()]}
    }))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut buf = Vec::with_capacity(8 + header.len() + raw.len());
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(&header);
    buf.extend_from_slice(raw);
    Ok(buf)
}

impl Request {
    fn parse(input: &Value) -> Result<Self> {
        let obj = input.as_object().context("input must be a JSON object")?;
        ensure!(obj.keys().all(|s| matches!(s.as_str(), "emb1_b64" | "seed" | "width" | "height" | "frames")),
            "unknown field");
        let number = |k: &str, default| -> Result<u32> {
            Ok(match obj.get(k) {
                Some(n) => u32::try_from(n.as_u64().context("expected unsigned integer")?)?,
                None => default,
            })
        };
        let width = number("width", 640)?;
        let height = number("height", 352)?;
        ensure!(matches!((width,height), (640,352) | (960,544) | (1280,704)), "invalid resolution");
        let frames = number("frames", 120)?;
        ensure!((1..=125).contains(&frames), "invalid frame count");
        let seed = number("seed", 1)?;
        let text = input["emb1_b64"].as_str().context("missing embedding")?;
        ensure!(text.len() <= MAX_RAW.div_ceil(3) * 4, "embedding too large");
        let embeds = convert(&B64.decode(text)?)?;
        Ok(Self {width, height, frames, seed, embeds})
    }

    fn render_args(&self, models: &Path) -> Result<Vec<String>> {
        let model = |file: &str| -> Result<String> {
            let path = models.join(file);
            ensure!(path.is_absolute() && path.is_file(), "model is unavailable");
            Ok(path.to_str().context("bad path")?.to_string())
        };
        // T2V has 8 latent frames/block and trims the first three decoded frames.
        let roll = (self.frames + 3).div_ceil(32) * 32 - 3;
        Ok(vec![
            "long".into(), "--backend".into(), "wgpu".into(), "--variant".into(), "longlive2".into(),
            "--transformer".into(), model("longlive2-5b.safetensors")?,
            "--tae".into(), model("taew2_2.safetensors")?,
            "--seed".into(), self.seed.to_string(), "--width".into(), self.width.to_string(),
            "--height".into(), self.height.to_string(), "--frames".into(), roll.to_string(),
            "--embeds".into(), "prompt.safetensors".into(), "--out".into(), "clip.y4m".into(),
        ])
    }

    fn encode(&self, dir: &Path, ffmpeg: &Path) -> Result<Vec<u8>> {
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-nostdin", "-v", "error", "-xerror", "-i", "clip.y4m", "-frames:v"])
            .arg(self.frames.to_string())
            .args(["-vf", "scale=in_range=full:out_range=limited:in_color_matrix=bt601:out_color_matrix=bt709",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-maxrate", "4800k",
                "-bufsize", "4800k", "-threads", "4", "-movflags", "+faststart", "clip.mp4"]);
        execute(&mut cmd, dir, 45)?;
        let video = dir.join("clip.mp4");
        ensure!((64..=VIDEO_LIMIT).contains(&video.metadata()?.len()), "invalid file size");
        let bytes = fs::read(video)?;
        ensure!(bytes.get(4..8) == Some(b"ftyp"), "invalid MP4");
        Ok(bytes)
    }
}

// The child renderer and codec don't inherit the queue's authorization headers.
fn execute(cmd: &mut Command, dir: &Path, seconds: u64) -> Result<()> {
    cmd.env_clear().env("HOME", dir).env("TMPDIR", dir)
        .current_dir(dir).stdin(Stdio::null()).stdout(Stdio::null());
    for name in ["LD_LIBRARY_PATH", "VK_DRIVER_FILES", "VK_ICD_FILENAMES", "NVIDIA_VISIBLE_DEVICES",
                 "NVIDIA_DRIVER_CAPABILITIES", "WGPU_BACKEND", "XDG_RUNTIME_DIR"] {
        if let Some(v) = std::env::var_os(name) { cmd.env(name, v); }
    }
    let mut child = cmd.spawn()?;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(seconds) {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "child failed with {status}");
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
    anyhow::bail!("execution timeout")
}

struct Scratch(PathBuf);
impl Scratch {
    fn create(root: &Path) -> Result<Self> {
        fs::create_dir_all(root)?;
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = root.canonicalize()?.join(format!("gia-{}-{nanos}", std::process::id()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&path)?;
        }
        #[cfg(not(unix))]
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn render(req: Request, root: &Path) -> Result<Value> {
    let work = Scratch::create(root)?;
    let args = req.render_args(weights::directory()?)?;
    fs::write(work.0.join("prompt.safetensors"), &req.embeds)?;
    execute(Command::new(std::env::current_exe()?).args(args), &work.0, 780)?;
    // A successfully exited renderer must have emitted the entire requested timeline.
    let min_len = u64::from(req.frames) * (6 + 3 * u64::from(req.width) * u64::from(req.height));
    ensure!(work.0.join("clip.y4m").metadata()?.len() >= min_len, "truncated render");
    let bytes = req.encode(&work.0, Path::new("/usr/local/bin/ffmpeg"))?;
    Ok(json!({"video_b64": B64.encode(bytes), "mime":"video/mp4", "frames":req.frames,
              "width":req.width, "height":req.height, "fps":FPS, "seed":req.seed}))
}

pub(super) fn run_job(_id: &str, input: &Value, root: &Path) -> Value {
    let Ok(req) = Request::parse(input) else { return json!({"error":"invalid LongLive input"}); };
    match render(req, root) {
        Ok(output) => json!({"output":output}),
        Err(e) => {
            eprintln!("LongLive render error: {e:#}");
            json!({"error":"LongLive render failed"})
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: u32) -> Vec<u8> {
        let mut w = b"EMB1\x01\x01".to_vec();
        w.extend(n.to_be_bytes());
        w.extend(4096u32.to_be_bytes());
        w.resize(14 + n as usize * 8192, 0);
        w[14..16].copy_from_slice(&0x3f80u16.to_le_bytes());
        w
    }
    fn request() -> Value { json!({"emb1_b64": B64.encode(sample(1))}) }

    #[test]
    fn strict_bf16_wire() {
        for n in [1u32, 29, 512] {
            let mut w = sample(n);
            let result = convert(&w).unwrap();
            let end = 8 + u64::from_le_bytes(result[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&result[8..end]).unwrap();
            assert_eq!(header["prompt_embeds"]["shape"], json!([n,4096]));
            assert_eq!(&result[end..], &w[14..]);
            assert!(convert(&w[1..]).is_err());
            assert!(convert(&w[..w.len()-1]).is_err());
            w[14..16].copy_from_slice(&0x7fc0u16.to_le_bytes());
            assert!(convert(&w).is_err());
        }
        let mut w = sample(1);
        for idx in [0usize,4,5,9,12] {
            w[idx] ^= 1;
            assert!(convert(&w).is_err());
            w[idx] ^= 1;
        }
    }

    #[test]
    fn rejects_untrusted_work() {
        for (k,v) in [("args",json!([])), ("uploads",json!({})), ("stage",json!([])),
            ("frames",json!(126)), ("frames",json!(0)), ("width",json!(1280)), ("seed",json!(-1)),
            ("height",json!(1.5)), ("seed",json!(4294967296u64)), ("emb1_b64",json!("bad"))] {
            let mut input = request();
            input[k] = v;
            assert!(run_job("", &input, Path::new("/unreachable"))["error"].is_string());
        }
    }

    #[test]
    fn fixed_args_and_cleanup() {
        let dir;
        {
            let base = Scratch::create(&std::env::temp_dir()).unwrap();
            dir = base.0.clone();
            for file in ["taew2_2.safetensors","longlive2-5b.safetensors"] {
                fs::write(dir.join(file), []).unwrap();
            }
            for (n,roll) in [(1,29),(29,29),(30,61),(61,61),(93,93),(120,125),(125,125)] {
                let mut input = request();
                input["frames"] = json!(n);
                let args = Request::parse(&input).unwrap().render_args(&dir).unwrap();
                assert_eq!(args[2], "wgpu");
                assert_eq!(args[4], "longlive2");
                assert_eq!(args[args.iter().position(|s| s=="--frames").unwrap()+1],roll.to_string());
            }
        }
        assert!(!dir.exists());
    }

    #[test]
    fn y4m_to_browser_mp4() {
        let Some(path) = std::env::var_os("GIA_TEST_FFMPEG") else { return };
        let dir = Scratch::create(&std::env::temp_dir()).unwrap();
        let mut input = request();
        input["frames"] = json!(3);
        let req = Request::parse(&input).unwrap();
        let mut frames = b"YUV4MPEG2 W640 H352 F24:1 Ip A1:1 C444 XCOLORRANGE=FULL\n".to_vec();
        for i in 0..4 {
            frames.extend_from_slice(b"FRAME\n");
            frames.extend(vec![i*48; 640*352]);
            frames.extend(vec![128; 640*352*2]);
        }
        fs::write(dir.0.join("clip.y4m"), frames).unwrap();
        let out = req.encode(&dir.0, Path::new(&path)).unwrap();
        assert!(out.windows(4).any(|w|w==b"avc1"));
        let stsz = out.windows(4).position(|w|w==b"stsz").unwrap();
        assert_eq!(out[stsz+12..stsz+16],3u32.to_be_bytes());
    }
}
