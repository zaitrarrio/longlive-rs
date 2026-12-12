//! A test executor: the same StableHLO programs compiled and run by jaxlib's
//! CPU client in a Python child process (`scripts/reference/jax_bridge.py`),
//! over a pipe. It exists so the backend's op programs and bookkeeping can be
//! held to the CPU reference (`longlive check`'s suite) on a machine with no
//! PJRT plugin; [`crate::Tpu::new`] never uses it.

use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::pjrt::ElemType;

struct Pipe {
    tx: BufWriter<ChildStdin>,
    rx: BufReader<ChildStdout>,
}

pub struct Bridge {
    pipe: Mutex<Pipe>,
    child: Mutex<Child>,
}

/// A device array in the child.
pub struct Id {
    bridge: Arc<Bridge>,
    pub id: u64,
}

impl Drop for Id {
    fn drop(&mut self) {
        self.bridge.send_only(&format!("free {}\n", self.id));
    }
}

/// A compiled program in the child.
pub struct ExeId {
    bridge: Arc<Bridge>,
    pub id: u64,
    pub outputs: usize,
}

impl Drop for ExeId {
    fn drop(&mut self) {
        self.bridge.send_only(&format!("freeexe {}\n", self.id));
    }
}

fn dtype(t: ElemType) -> &'static str {
    match t {
        ElemType::F32 => "f32",
        ElemType::Bf16 => "bf16",
        ElemType::U32 => "u32",
        ElemType::S32 => "s32",
        other => panic!("bridge: no dtype {other:?}"),
    }
}

impl Bridge {
    /// Start `python -I script`.
    pub fn spawn(python: &Path, script: &Path) -> Result<Arc<Bridge>, String> {
        let mut child = Command::new(python)
            .arg("-I")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("{}: {e}", python.display()))?;
        let tx = BufWriter::new(child.stdin.take().expect("stdin"));
        let rx = BufReader::new(child.stdout.take().expect("stdout"));
        let b = Arc::new(Bridge {
            pipe: Mutex::new(Pipe { tx, rx }),
            child: Mutex::new(child),
        });
        b.request("hello\n", &[]).map(|_| b)
    }

    fn send_only(&self, head: &str) {
        let mut p = self.pipe.lock().unwrap();
        let _ = p.tx.write_all(head.as_bytes());
    }

    /// One request: a header line and a payload; returns the reply's words
    /// (after `ok`) and its payload when the reply announces one (`ok bytes N`).
    fn request(&self, head: &str, payload: &[u8]) -> Result<(Vec<String>, Vec<u8>), String> {
        let mut p = self.pipe.lock().unwrap();
        p.tx.write_all(head.as_bytes())
            .and_then(|_| p.tx.write_all(payload))
            .and_then(|_| p.tx.flush())
            .map_err(|e| format!("bridge: {e}"))?;
        let mut line = String::new();
        p.rx.read_line(&mut line)
            .map_err(|e| format!("bridge: {e}"))?;
        let words: Vec<String> = line.split_whitespace().map(str::to_string).collect();
        match words.first().map(String::as_str) {
            Some("ok") => {
                let rest = words[1..].to_vec();
                if rest.first().map(String::as_str) == Some("bytes") {
                    let n: usize = rest[1].parse().map_err(|_| "bridge: bad length")?;
                    let mut buf = vec![0u8; n];
                    p.rx.read_exact(&mut buf)
                        .map_err(|e| format!("bridge: {e}"))?;
                    Ok((rest, buf))
                } else {
                    Ok((rest, Vec::new()))
                }
            }
            Some("err") => {
                let n: usize = words[1].parse().unwrap_or(0);
                let mut buf = vec![0u8; n];
                let _ = p.rx.read_exact(&mut buf);
                Err(String::from_utf8_lossy(&buf).into_owned())
            }
            _ => Err(format!("bridge: unexpected reply {line:?} (child exited?)")),
        }
    }

    pub fn compile(self: &Arc<Self>, mlir: &str, outputs: usize) -> Result<ExeId, String> {
        let (w, _) = self.request(
            &format!("compile {} {outputs}\n", mlir.len()),
            mlir.as_bytes(),
        )?;
        Ok(ExeId {
            bridge: self.clone(),
            id: w[0].parse().unwrap(),
            outputs,
        })
    }

    pub fn upload(
        self: &Arc<Self>,
        bytes: &[u8],
        ty: ElemType,
        dims: &[i64],
    ) -> Result<Id, String> {
        let dims_s: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
        let (w, _) = self.request(
            &format!(
                "upload {} {} {} {}\n",
                dtype(ty),
                dims.len(),
                dims_s.join(" "),
                bytes.len()
            ),
            bytes,
        )?;
        Ok(Id {
            bridge: self.clone(),
            id: w[0].parse().unwrap(),
        })
    }

    pub fn execute(self: &Arc<Self>, exe: &ExeId, args: &[&Id]) -> Result<Vec<Id>, String> {
        let ids: Vec<String> = args.iter().map(|a| a.id.to_string()).collect();
        let (w, _) = self.request(
            &format!("exec {} {} {}\n", exe.id, args.len(), ids.join(" ")),
            &[],
        )?;
        Ok(w[1..]
            .iter()
            .map(|s| Id {
                bridge: self.clone(),
                id: s.parse().unwrap(),
            })
            .collect())
    }

    pub fn download(&self, id: &Id) -> Result<Vec<u8>, String> {
        self.request(&format!("download {}\n", id.id), &[])
            .map(|(_, b)| b)
    }

    pub fn sync(&self) {
        let _ = self.request("sync\n", &[]);
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        if let Ok(mut p) = self.pipe.lock() {
            let _ = p.tx.write_all(b"quit\n");
            let _ = p.tx.flush();
        }
        if let Ok(mut c) = self.child.lock() {
            let _ = c.wait();
        }
    }
}
