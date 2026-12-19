//! Two exact R2 objects, accessed only via the private weight route. No URLs
//! or credentials are accepted from jobs. SHA256 values from upstream
//! docs/runs/2026-12-06-runpod-pro6000-real-weights/fetch-convert.log.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File}, io::{Read, Write}, path::{Path, PathBuf},
    sync::OnceLock, time::{Duration, Instant},
};

const BASE: &str = "https://encoders.gialabs.sh/internal/weights";
const CHUNK: u64 = 64 * 1024 * 1024;
const ROOT: &str = "/tmp/gia-longlive-564d3ef";
const BUDGET: Duration = Duration::from_secs(800);
static READY: OnceLock<PathBuf> = OnceLock::new();
struct Asset(&'static str, u64, &'static str);
const FILES: [Asset; 2] = [
    Asset("taew2_2.safetensors", 22_848_048,
        "b84609b2a133d48434bd9636bfcb44bf05168dc436e2d3cecf26256faa1f5325"),
    Asset("longlive2-5b.safetensors", 9_999_660_192,
        "4a1e3764ca58e6e3d2881bcf4215e6b1df9624ac060063545c0bc7c65416ea8c"),
];

fn transfer(mut reader: impl Read, mut sink: impl Write, sha: &mut Sha256, n: u64) -> Result<()> {
    let mut buffer = vec![0u8; 256 * 1024];
    let mut left = n;
    while left != 0 {
        let limit = left.min(buffer.len() as u64) as usize;
        let count = reader.read(&mut buffer[..limit])?;
        ensure!(count != 0, "truncated weight");
        sink.write_all(&buffer[..count])?;
        sha.update(&buffer[..count]);
        left -= count as u64;
    }
    ensure!(reader.read(&mut buffer[..1])? == 0, "oversized weight");
    Ok(())
}

fn verify(path: &Path, asset: &Asset) -> Result<()> {
    let file = File::open(path)?;
    ensure!(file.metadata()?.len() == asset.1, "wrong weight length");
    let mut hash = Sha256::new();
    transfer(file, std::io::sink(), &mut hash, asset.1)?;
    ensure!(format!("{:x}", hash.finalize()) == asset.2, "wrong model digest");
    Ok(())
}

fn fetch(dest: &Path, asset: &Asset, secret: &str, start: Instant) -> Result<()> {
    let part = dest.with_extension("partial");
    let http = ureq::AgentBuilder::new().redirects(0)
        .timeout_connect(Duration::from_secs(10)).build();
    let result = (|| -> Result<()> {
        let mut file = File::create(&part)?;
        let mut hash = Sha256::new();
        let mut retries = 4;
        for begin in (0..asset.1).step_by(CHUNK as usize) {
            let end = (begin + CHUNK).min(asset.1) - 1;
            let n = end - begin + 1;
            let mut try_range = || -> Result<Sha256> {
                let remaining = BUDGET.checked_sub(start.elapsed()).context("model fetch timeout")?;
                let response = http.get(&format!("{BASE}/{}", asset.0))
                    .set("Authorization",&format!("Bearer {secret}"))
                    .set("Range",&format!("bytes={begin}-{end}"))
                    .set("Accept-Encoding","identity")
                    .timeout(remaining.min(Duration::from_secs(90)))
                    .call().map_err(|e|super::Failure("weights",match e{
                        ureq::Error::Status(401|403,_)=>"authorization_failed",
                        ureq::Error::Status(404,_)=>"route_or_credentials",
                        ureq::Error::Status(416,_)=>"range_rejected",
                        ureq::Error::Status(429,_)=>"rate_limited",
                        ureq::Error::Status(_,_)=>"upstream_http_error",
                        ureq::Error::Transport(_)=>"network_error",
                    }))?;
                let expected = format!("bytes {begin}-{end}/{}", asset.1);
                ensure!(response.status()==206 && response.header("Content-Range")==Some(expected.as_str()),
                    "invalid content range");
                ensure!(response.header("Content-Length").and_then(|s|s.parse::<u64>().ok())==Some(n),
                    "invalid range length");
                use std::io::Seek;
                file.seek(std::io::SeekFrom::Start(begin))?;
                let mut trial = hash.clone();
                transfer(response.into_reader(), &mut file, &mut trial, n)?;
                Ok(trial)
            };
            loop {
                match try_range() {
                    Ok(next) => { hash = next; break; }
                    Err(_) if retries > 0 && start.elapsed() < BUDGET => {
                        retries -= 1;
                        std::thread::sleep(Duration::from_secs(1));
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        ensure!(file.metadata()?.len() == asset.1 && format!("{:x}",hash.finalize()) == asset.2,
            "model integrity check failed");
        drop(file);
        fs::rename(&part, dest)?;
        Ok(())
    })();
    if result.is_err() { let _ = fs::remove_file(&part); }
    result
}

// The upstream queue processes one job at a time. Check the immutable model
// mount or disk cache once per worker process, including after a cold restart.
pub(super) fn directory() -> Result<&'static Path> {
    if let Some(root) = READY.get() { return Ok(root); }
    let mount = std::env::var_os("LONGLIVE_MODEL_DIR").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/runpod-volume/longlive-rs"));
    let mounted = FILES.iter().all(|a| mount.join(a.0).is_file());
    let root = if mounted { mount } else { PathBuf::from(ROOT) };
    if !mounted { fs::create_dir_all(&root)?; }
    let start = Instant::now();
    for asset in &FILES {
        let file = root.join(asset.0);
        if mounted { verify(&file, asset)?; continue; }
        if file.is_file() && verify(&file, asset).is_ok() { continue; }
        let token = std::env::var("LONGLIVE_WEIGHTS_TOKEN")
            .context("model volume or weight service token required")?;
        ensure!(!token.is_empty(), "weight service token required");
        fetch(&file, asset, &token, start)?;
    }
    let _ = READY.set(root);
    Ok(READY.get().unwrap().as_path())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncation_overflow_and_digest_changes() {
        let mut hash = Sha256::new();
        let mut bytes = vec![];
        transfer(&b"abc"[..],&mut bytes,&mut hash,3).unwrap();
        assert_eq!(bytes, b"abc");
        assert!(transfer(&b"a"[..],&mut vec![],&mut hash,2).is_err());
        assert!(transfer(&b"abc"[..],&mut vec![],&mut hash,2).is_err());
        let tmp = super::super::Scratch::create(&std::env::temp_dir()).unwrap();
        let path = tmp.0.join("test");
        let fixture = Asset("test",3,"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        fs::write(&path,b"abc").unwrap();
        verify(&path,&fixture).unwrap();
        fs::write(&path,b"abd").unwrap();
        assert!(verify(&path,&fixture).is_err());
    }
}
