//! Google TPU backend: every op is a small StableHLO program compiled through
//! the PJRT C API of `libtpu.so` (the plugin JAX and PyTorch/XLA load on a
//! Cloud TPU VM) and cached by its text, run on the first TPU core.
//!
//! - Buffers are flat 1-D device arrays like every other backend's. XLA
//!   arrays are immutable, so an op that writes `out` returns its new
//!   contents; when it reads the old contents too (a partial write, an
//!   in-place op) the argument is donated (`tf.aliasing_output`) and XLA
//!   updates it in place. Row offsets, slots and step scalars are runtime
//!   arguments, so one program serves every block of a rollout.
//! - Activations are bf16 (the MXU's input type), as on CUDA; reductions,
//!   softmax and norms run in f32 and the GEMMs accumulate in f32.
//!   `LONGLIVE_TPU_F32=1` keeps f32 activations and weights with
//!   `precision = HIGHEST` (for checking against the CPU at 2e-3). Tables
//!   (`upload_table`) are f32, packed words (`alloc_words`) u32.
//! - Native: everything a bf16 / int8 / int4 rollout and both decoders use.
//!   Run on the host through the CPU reference (download, compute, upload;
//!   counted in the profile report): the 4-bit K/V cache, TriAttention's
//!   scores and gather, the 8-bit attention recipes, VSA, and the GEMMs of
//!   MXFP8 / NVFP4 W4A4 weights (their activation rounding). int8 / int4 /
//!   NVFP4 weights are expanded to bf16 at load.
//! - Attention runs in query chunks so the f32 score block stays under
//!   `LONGLIVE_TPU_ATTN_MB` (default 1024).
//!
//! The executor is either a PJRT plugin ([`Tpu::new`]) or, for tests, jaxlib's
//! CPU client in a child process ([`Tpu::with_bridge`]); both compile the same
//! programs.

pub mod bridge;
pub mod hlo;
pub mod pjrt;

use hlo::{Cmp, Fun, Ty, V};
use longlive_core::backend::{
    Act, Backend, Conv3dShape, ConvEpilogue, ConvShape, ModLayout, NormKind, PackShape,
    avg_down_pad, dup_up_dims,
};
use longlive_core::quant::{Mxfp8, Nvfp4, Q4, Q8};
use longlive_core::vsa::VsaSpec;
use longlive_cpu::{Cpu, CpuBuf, CpuWeight};
use pjrt::ElemType;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

// ---- executor ---------------------------------------------------------------

enum Dev {
    Pjrt {
        client: pjrt::Client,
        pending: Mutex<Vec<pjrt::Event>>,
    },
    Bridge(Arc<bridge::Bridge>),
}

enum Handle {
    Pjrt(pjrt::Buffer),
    Bridge(bridge::Id),
}

enum Exe {
    Pjrt(pjrt::Executable),
    Bridge(bridge::ExeId),
}

fn elem(ty: Ty) -> ElemType {
    match ty {
        Ty::F32 => ElemType::F32,
        Ty::Bf16 => ElemType::Bf16,
        Ty::U32 => ElemType::U32,
        Ty::I32 => ElemType::S32,
        Ty::Pred => ElemType::Pred,
    }
}

impl Dev {
    fn upload(&self, bytes: &[u8], ty: Ty, dims: &[usize]) -> Handle {
        let dims: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
        match self {
            Dev::Pjrt { client, .. } => Handle::Pjrt(
                client
                    .upload(bytes, elem(ty), &dims)
                    .unwrap_or_else(|e| panic!("tpu upload: {e}")),
            ),
            Dev::Bridge(b) => Handle::Bridge(
                b.upload(bytes, elem(ty), &dims)
                    .unwrap_or_else(|e| panic!("tpu upload: {e}")),
            ),
        }
    }

    fn download(&self, h: &Handle, bytes: usize) -> Vec<u8> {
        match (self, h) {
            (Dev::Pjrt { .. }, Handle::Pjrt(b)) => {
                let mut out = vec![0u8; bytes];
                b.to_host(&mut out)
                    .unwrap_or_else(|e| panic!("tpu download: {e}"));
                out
            }
            (Dev::Bridge(br), Handle::Bridge(id)) => {
                let out = br
                    .download(id)
                    .unwrap_or_else(|e| panic!("tpu download: {e}"));
                assert_eq!(out.len(), bytes, "tpu download size");
                out
            }
            _ => unreachable!("handle of another executor"),
        }
    }

    fn compile(&self, text: &str, outputs: usize) -> Result<Exe, String> {
        match self {
            Dev::Pjrt { client, .. } => client.compile(text, outputs).map(Exe::Pjrt),
            Dev::Bridge(b) => b.compile(text, outputs).map(Exe::Bridge),
        }
    }

    fn execute(&self, exe: &Exe, args: &[&Handle]) -> Vec<Handle> {
        match (self, exe) {
            (Dev::Pjrt { client, pending }, Exe::Pjrt(e)) => {
                let args: Vec<&pjrt::Buffer> = args
                    .iter()
                    .map(|h| match h {
                        Handle::Pjrt(b) => b,
                        Handle::Bridge(_) => unreachable!(),
                    })
                    .collect();
                let (outs, ev) = client
                    .execute(e, &args)
                    .unwrap_or_else(|e| panic!("tpu execute: {e}"));
                if let Some(ev) = ev {
                    let mut p = pending.lock().unwrap();
                    if p.len() >= 64 {
                        p.retain(|e| !e.is_ready());
                    }
                    p.push(ev);
                }
                outs.into_iter().map(Handle::Pjrt).collect()
            }
            (Dev::Bridge(b), Exe::Bridge(e)) => {
                let args: Vec<&bridge::Id> = args
                    .iter()
                    .map(|h| match h {
                        Handle::Bridge(i) => i,
                        Handle::Pjrt(_) => unreachable!(),
                    })
                    .collect();
                b.execute(e, &args)
                    .unwrap_or_else(|e| panic!("tpu execute: {e}"))
                    .into_iter()
                    .map(Handle::Bridge)
                    .collect()
            }
            _ => unreachable!("executable of another executor"),
        }
    }

    fn sync(&self) {
        match self {
            Dev::Pjrt { pending, .. } => {
                let evs: Vec<pjrt::Event> = std::mem::take(&mut *pending.lock().unwrap());
                for e in evs {
                    if let Err(e) = e.wait() {
                        panic!("tpu: {e}");
                    }
                }
            }
            Dev::Bridge(b) => b.sync(),
        }
    }
}

// ---- buffers ----------------------------------------------------------------

struct Slot {
    h: Handle,
    len: usize,
    ty: Ty,
}

/// A flat device array: activations (bf16, or f32 under `LONGLIVE_TPU_F32`),
/// an f32 table, or u32 words.
pub struct TpuBuf(Arc<Mutex<Slot>>);

impl TpuBuf {
    fn key(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
    fn meta(&self) -> (usize, Ty) {
        let s = self.0.lock().unwrap();
        (s.len, s.ty)
    }
}

/// A `[rows, cols]` weight on the device; MXFP8 and NVFP4 W4A4 keep the CPU
/// reference's copy for their host GEMM.
pub struct TpuWeight {
    h: Handle,
    rows: usize,
    cols: usize,
    ty: Ty,
    host: Option<CpuWeight>,
}

fn to_bytes(data: &[f32], ty: Ty) -> Vec<u8> {
    match ty {
        Ty::F32 => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        Ty::Bf16 => data
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
        // Words: an f32's bits are the word ([`Backend::alloc_words`]).
        Ty::U32 => data
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect(),
        Ty::I32 | Ty::Pred => unreachable!(),
    }
}

fn from_bytes(b: &[u8], ty: Ty) -> Vec<f32> {
    match ty {
        Ty::F32 | Ty::U32 => b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        Ty::Bf16 => b
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        Ty::I32 | Ty::Pred => unreachable!(),
    }
}

fn bytes_of(ty: Ty) -> usize {
    elem(ty).bytes()
}

// ---- programs -----------------------------------------------------------------

enum In<'a> {
    Buf(&'a TpuBuf, V),
    Weight(&'a TpuWeight),
    Small(Vec<u8>, Ty, usize),
}

/// One program under construction: its parameters bound to buffers, its
/// outputs to the buffers they replace.
struct Op<'a> {
    name: &'static str,
    f: Fun,
    ins: Vec<In<'a>>,
    outs: Vec<(&'a TpuBuf, V)>,
    /// f32 programs dot with HIGHEST precision.
    highest: bool,
}

impl<'a> Op<'a> {
    fn new(name: &'static str, highest: bool) -> Self {
        Op {
            name,
            f: Fun::new(),
            ins: Vec::new(),
            outs: Vec::new(),
            highest,
        }
    }

    /// The whole buffer as a parameter (bound once per buffer).
    fn raw(&mut self, b: &'a TpuBuf) -> V {
        for i in &self.ins {
            if let In::Buf(x, v) = i
                && x.key() == b.key()
            {
                return v.clone();
            }
        }
        let (len, ty) = b.meta();
        let v = self.f.param(ty, &[len], None);
        self.ins.push(In::Buf(b, v.clone()));
        v
    }

    /// The buffer's values in f32 (words reinterpreted).
    fn f32(&mut self, b: &'a TpuBuf) -> V {
        let v = self.raw(b);
        self.as_f32(&v)
    }

    fn as_f32(&mut self, v: &V) -> V {
        match v.ty {
            Ty::U32 => self.f.bitcast(v, Ty::F32),
            _ => self.f.convert(v, Ty::F32),
        }
    }

    /// The first `n` values of `b` in f32, shaped `shape`.
    fn view(&mut self, b: &'a TpuBuf, shape: &[usize]) -> V {
        let n: usize = shape.iter().product();
        let v = self.f32(b);
        let p = self.f.prefix(&v, n);
        self.f.reshape(&p, shape)
    }

    fn weight(&mut self, w: &'a TpuWeight) -> V {
        let v = self.f.param(w.ty, &[w.rows, w.cols], None);
        self.ins.push(In::Weight(w));
        v
    }

    /// Runtime i32 scalars (one parameter).
    fn ints(&mut self, xs: &[usize]) -> Vec<V> {
        let bytes: Vec<u8> = xs
            .iter()
            .flat_map(|&x| {
                i32::try_from(x)
                    .expect("tpu: offset past 2^31 elements")
                    .to_le_bytes()
            })
            .collect();
        let p = self.f.param(Ty::I32, &[xs.len()], None);
        self.ins.push(In::Small(bytes, Ty::I32, xs.len()));
        (0..xs.len())
            .map(|i| {
                let s = self.f.slice(&p, &[i], &[i + 1]);
                self.f.reshape(&s, &[])
            })
            .collect()
    }

    /// Runtime f32 scalars (one parameter).
    fn floats(&mut self, xs: &[f32]) -> Vec<V> {
        let bytes: Vec<u8> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let p = self.f.param(Ty::F32, &[xs.len()], None);
        self.ins.push(In::Small(bytes, Ty::F32, xs.len()));
        (0..xs.len())
            .map(|i| {
                let s = self.f.slice(&p, &[i], &[i + 1]);
                self.f.reshape(&s, &[])
            })
            .collect()
    }

    fn zero_i(&mut self) -> V {
        self.f.scalar(Ty::I32, 0.0)
    }

    /// `v` (any shape, f32 or the buffer's type) as `b`'s new whole contents.
    fn store(&mut self, b: &'a TpuBuf, v: &V) {
        let (len, ty) = b.meta();
        let flat = self.f.reshape(v, &[len]);
        let flat = match (flat.ty, ty) {
            (a, b) if a == b => flat,
            (Ty::F32, Ty::U32) => self.f.bitcast(&flat, Ty::U32),
            (_, t) => self.f.convert(&flat, t),
        };
        for i in &self.ins {
            if let In::Buf(x, p) = i
                && x.key() == b.key()
            {
                let p = p.clone();
                self.f.alias(&p, self.outs.len());
            }
        }
        self.outs.push((b, flat));
    }

    /// Write `v` (f32, flattened) into `b` at element `off` (a runtime
    /// scalar, or `None` for 0), keeping the rest of `b`.
    fn write_at(&mut self, b: &'a TpuBuf, off: Option<&V>, v: &V) {
        let (len, ty) = b.meta();
        let n = v.elems();
        assert!(n <= len, "{}: writing {n} into {len}", self.name);
        let flat = self.f.reshape(v, &[n]);
        if n == len && off.is_none() {
            self.store(b, &flat);
            return;
        }
        let old = self.raw(b);
        let flat = match (flat.ty, ty) {
            (a, b) if a == b => flat,
            (Ty::F32, Ty::U32) => self.f.bitcast(&flat, Ty::U32),
            (_, t) => self.f.convert(&flat, t),
        };
        let z = self.zero_i();
        let off = off.cloned().unwrap_or(z);
        let new = self.f.dus(&old, &flat, &[&off]);
        self.store(b, &new);
    }

    /// The activation type matmul operands use: both inputs' type when they
    /// agree, else f32.
    fn mm_pair(&mut self, a: &V, b: &V) -> (V, V) {
        if a.ty == b.ty {
            (a.clone(), b.clone())
        } else {
            (self.f.convert(a, Ty::F32), self.f.convert(b, Ty::F32))
        }
    }
}

/// Uploaded scalar arguments, by bytes and type.
type SmallCache = HashMap<(Vec<u8>, Ty), Arc<Handle>>;

/// Counters for the profile report.
#[derive(Default)]
struct Stats {
    runs: BTreeMap<&'static str, usize>,
    host: BTreeMap<&'static str, usize>,
    compiles: usize,
    compile_secs: f64,
}

pub struct Tpu {
    dev: Dev,
    act: Ty,
    wty: Ty,
    highest: bool,
    desc: String,
    cache: Mutex<HashMap<String, Arc<Exe>>>,
    small: Mutex<SmallCache>,
    stats: Mutex<Stats>,
    attn_bytes: usize,
    cpu: Cpu,
}

/// The PJRT plugin to load: `LONGLIVE_PJRT_PLUGIN`, else `TPU_LIBRARY_PATH`
/// (JAX's variable), else `libtpu/libtpu.so` in a Python site-packages
/// directory (`pip install libtpu`), else `libtpu.so` on the loader's path.
pub fn plugin_path() -> PathBuf {
    for var in ["LONGLIVE_PJRT_PLUGIN", "TPU_LIBRARY_PATH"] {
        if let Some(p) = std::env::var_os(var).filter(|p| !p.is_empty()) {
            return PathBuf::from(p);
        }
    }
    site_libtpu().unwrap_or_else(|| PathBuf::from("libtpu.so"))
}

fn site_libtpu() -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = vec!["/usr/lib".into(), "/usr/local/lib".into()];
    if let Some(h) = std::env::var_os("HOME") {
        roots.push(Path::new(&h).join(".local/lib"));
    }
    if let Some(v) = std::env::var_os("VIRTUAL_ENV") {
        roots.push(Path::new(&v).join("lib"));
    }
    for root in roots {
        let Ok(rd) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut pys: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("python3"))
            })
            .collect();
        pys.sort();
        for py in pys.iter().rev() {
            for sub in ["site-packages", "dist-packages"] {
                let p = py.join(sub).join("libtpu/libtpu.so");
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Whether this looks like a TPU host: a findable `libtpu.so` and a TPU
/// device node (`/dev/accel*` on v2–v4, `/dev/vfio/*` on v5e and later).
/// Opens nothing: `libtpu` takes the chips per process.
pub fn available() -> bool {
    let plugin = plugin_path();
    let found = plugin.is_file();
    let node = (0..8).any(|i| Path::new(&format!("/dev/accel{i}")).exists())
        || std::fs::read_dir("/dev/vfio").is_ok_and(|d| {
            d.flatten()
                .any(|e| e.file_name().to_str().is_some_and(|n| n != "vfio"))
        });
    found && node
}

fn env_f32() -> bool {
    std::env::var("LONGLIVE_TPU_F32").is_ok_and(|v| v == "1")
}

impl Tpu {
    /// Load the PJRT plugin ([`plugin_path`]) and open its first device.
    pub fn new() -> Result<Tpu, String> {
        let path = plugin_path();
        let api = pjrt::Api::load(&path)?;
        let version = api.version;
        let client = pjrt::Client::new(api)?;
        let desc = format!(
            "PJRT {}.{} {} {}, {}, device 0 of {}",
            version.0,
            version.1,
            client.platform_name(),
            // libtpu's version is several lines ("…\nBuilt on …"): one line.
            client
                .platform_version()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
            client.device_kind(),
            client.devices
        );
        Ok(Self::with_dev(
            Dev::Pjrt {
                client,
                pending: Mutex::new(Vec::new()),
            },
            desc,
            env_f32(),
        ))
    }

    /// The test executor (`scripts/reference/jax_bridge.py` under `python`,
    /// which needs jax); `f32` as `LONGLIVE_TPU_F32`.
    pub fn with_bridge(python: &Path, script: &Path, f32: bool) -> Result<Tpu, String> {
        let b = bridge::Bridge::spawn(python, script)?;
        Ok(Self::with_dev(
            Dev::Bridge(b),
            "jaxlib CPU bridge (test executor)".into(),
            f32,
        ))
    }

    fn with_dev(dev: Dev, desc: String, f32: bool) -> Tpu {
        let act = if f32 { Ty::F32 } else { Ty::Bf16 };
        let attn_mb: usize = std::env::var("LONGLIVE_TPU_ATTN_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024);
        Tpu {
            dev,
            act,
            wty: act,
            highest: f32,
            desc,
            cache: Mutex::new(HashMap::new()),
            small: Mutex::new(HashMap::new()),
            stats: Mutex::new(Stats::default()),
            attn_bytes: attn_mb.max(1) << 20,
            cpu: Cpu,
        }
    }

    /// Whether activations are f32 (`LONGLIVE_TPU_F32=1`).
    pub fn f32_activations(&self) -> bool {
        self.act == Ty::F32
    }

    fn op(&self, name: &'static str) -> Op<'_> {
        Op::new(name, self.highest)
    }

    fn new_buf(&self, h: Handle, len: usize, ty: Ty) -> TpuBuf {
        TpuBuf(Arc::new(Mutex::new(Slot { h, len, ty })))
    }

    fn upload_ty(&self, data: &[f32], ty: Ty) -> TpuBuf {
        let h = self.dev.upload(&to_bytes(data, ty), ty, &[data.len()]);
        self.new_buf(h, data.len(), ty)
    }

    fn zeros(&self, len: usize, ty: Ty) -> TpuBuf {
        let mut f = Fun::new();
        let z = f.splat(ty, &[len], 0.0);
        let text = f.finish(&[&z]);
        let exe = self.exe(&text, 1);
        let mut outs = self.dev.execute(&exe, &[]);
        self.new_buf(outs.pop().unwrap(), len, ty)
    }

    fn exe(&self, text: &str, outputs: usize) -> Arc<Exe> {
        if let Some(e) = self.cache.lock().unwrap().get(text) {
            return e.clone();
        }
        let t0 = Instant::now();
        let e = Arc::new(
            self.dev
                .compile(text, outputs)
                .unwrap_or_else(|e| panic!("tpu compile: {e}\n{text}")),
        );
        let mut s = self.stats.lock().unwrap();
        s.compiles += 1;
        s.compile_secs += t0.elapsed().as_secs_f64();
        drop(s);
        self.cache
            .lock()
            .unwrap()
            .insert(text.to_string(), e.clone());
        e
    }

    fn small(&self, bytes: &[u8], ty: Ty, n: usize) -> Arc<Handle> {
        let key = (bytes.to_vec(), ty);
        if let Some(h) = self.small.lock().unwrap().get(&key) {
            return h.clone();
        }
        let h = Arc::new(self.dev.upload(bytes, ty, &[n]));
        let mut m = self.small.lock().unwrap();
        if m.len() >= 4096 {
            m.clear();
        }
        m.insert(key, h.clone());
        h
    }

    /// Compile (once) and run `op`, replacing its outputs' arrays.
    fn run(&self, op: Op<'_>) {
        let Op {
            name, f, ins, outs, ..
        } = op;
        assert!(!outs.is_empty(), "{name}: no output");
        let refs: Vec<&V> = outs.iter().map(|(_, v)| v).collect();
        let text = f.finish(&refs);
        let exe = self.exe(&text, outs.len());
        // Lock every bound buffer once, in parameter order.
        let mut guards: Vec<(usize, MutexGuard<'_, Slot>)> = Vec::new();
        let mut smalls: Vec<Arc<Handle>> = Vec::new();
        enum ArgRef {
            Guard(usize),
            Weight,
            Small(usize),
        }
        let mut order = Vec::new();
        for i in &ins {
            match i {
                In::Buf(b, _) => {
                    order.push(ArgRef::Guard(guards.len()));
                    guards.push((b.key(), b.0.lock().unwrap()));
                }
                In::Weight(_) => order.push(ArgRef::Weight),
                In::Small(bytes, ty, n) => {
                    order.push(ArgRef::Small(smalls.len()));
                    smalls.push(self.small(bytes, *ty, *n));
                }
            }
        }
        let new = {
            let mut args: Vec<&Handle> = Vec::new();
            for (i, a) in ins.iter().zip(&order) {
                match (i, a) {
                    (_, ArgRef::Guard(g)) => args.push(&guards[*g].1.h),
                    (In::Weight(w), ArgRef::Weight) => args.push(&w.h),
                    (_, ArgRef::Small(s)) => args.push(&smalls[*s]),
                    _ => unreachable!(),
                }
            }
            self.dev.execute(&exe, &args)
        };
        for ((b, _), h) in outs.iter().zip(new) {
            if let Some((_, g)) = guards.iter_mut().find(|(k, _)| *k == b.key()) {
                g.h = h;
            } else {
                b.0.lock().unwrap().h = h;
            }
        }
        drop(guards);
        *self.stats.lock().unwrap().runs.entry(name).or_default() += 1;
    }

    /// Run `f` on the CPU reference over host copies of `bufs`, then upload
    /// the buffers listed in `outs` back (whole).
    fn host(
        &self,
        name: &'static str,
        bufs: &[&TpuBuf],
        outs: &[usize],
        f: impl FnOnce(&Cpu, &[CpuBuf]),
    ) {
        let mut uniq: Vec<(usize, CpuBuf)> = Vec::new();
        let mut cpu_bufs = Vec::new();
        for b in bufs {
            if let Some((_, c)) = uniq.iter().find(|(k, _)| *k == b.key()) {
                cpu_bufs.push(c.clone());
            } else {
                let c = self.cpu.upload(&self.download(b));
                uniq.push((b.key(), c.clone()));
                cpu_bufs.push(c);
            }
        }
        f(&self.cpu, &cpu_bufs);
        for &o in outs {
            let data = self.cpu.download(&cpu_bufs[o]);
            let mut s = bufs[o].0.lock().unwrap();
            s.h = self.dev.upload(&to_bytes(&data, s.ty), s.ty, &[s.len]);
        }
        *self.stats.lock().unwrap().host.entry(name).or_default() += 1;
    }

    /// Rows of the modulation slot `slot` for `rows` activation rows,
    /// `[rows, dim]` f32.
    fn mod_rows(
        op: &mut Op<'_>,
        mods: &V,
        layout: ModLayout,
        rows: usize,
        dim: usize,
        slot: usize,
    ) -> V {
        if layout.period == 0 {
            let s = op.f.slice(mods, &[slot * dim], &[(slot + 1) * dim]);
            op.f.bcast(&s, &[rows, dim], &[1])
        } else {
            let (p, slots) = (layout.period, layout.slots);
            let t = rows.div_ceil(p);
            let m = op.f.prefix(mods, t * slots * dim);
            let m = op.f.reshape(&m, &[t, slots, dim]);
            let m = op.f.slice(&m, &[0, slot, 0], &[t, slot + 1, dim]);
            let m = op.f.reshape(&m, &[t, dim]);
            let m = op.f.bcast(&m, &[t, p, dim], &[0, 2]);
            let m = op.f.reshape(&m, &[t * p, dim]);
            op.f.slice(&m, &[0, 0], &[rows, dim])
        }
    }

    /// LayerNorm of `x` `[rows, dim]` (f32), then the affine or modulation.
    fn norm<'a>(
        op: &mut Op<'a>,
        x: &V,
        rows: usize,
        dim: usize,
        norm: NormKind<'a, TpuBuf>,
        mods: Option<(&V, ModLayout)>,
        eps: f32,
    ) -> V {
        let shape = [rows, dim];
        let s = op.f.sum(x, &[1]);
        let mean = op.f.div_c(&s, dim as f64);
        let mean = op.f.bcast(&mean, &shape, &[0]);
        let xc = op.f.sub(x, &mean);
        let sq = op.f.mul(&xc, &xc);
        let var = op.f.sum(&sq, &[1]);
        let var = op.f.div_c(&var, dim as f64);
        let var = op.f.add_c(&var, eps as f64);
        let sd = op.f.sqrt(&var);
        let one = op.f.splat_like(&sd, 1.0);
        let inv = op.f.div(&one, &sd);
        let inv = op.f.bcast(&inv, &shape, &[0]);
        let y = op.f.mul(&xc, &inv);
        match norm {
            NormKind::Affine { w, b } => {
                let w = op.view(w, &[dim]);
                let b = op.view(b, &[dim]);
                let w = op.f.bcast(&w, &shape, &[1]);
                let b = op.f.bcast(&b, &shape, &[1]);
                let y = op.f.mul(&y, &w);
                op.f.add(&y, &b)
            }
            NormKind::Mod { scale, shift } => {
                let (m, layout) = mods.expect("modulated norm without a table");
                let sc = Self::mod_rows(op, m, layout, rows, dim, scale);
                let sh = Self::mod_rows(op, m, layout, rows, dim, shift);
                let sc1 = op.f.add_c(&sc, 1.0);
                let y = op.f.mul(&y, &sc1);
                op.f.add(&y, &sh)
            }
        }
    }

    /// Rotate `x` `[a, b, hd]` (f32) by RoPE tables `[b, hd / 2]`, interleaved pairs.
    fn rope(op: &mut Op<'_>, x: &V, cos: &V, sin: &V) -> V {
        let (a, b, hd) = (x.shape[0], x.shape[1], x.shape[2]);
        let half = hd / 2;
        let v = op.f.reshape(x, &[a, b, half, 2]);
        let x1 = op.f.slice(&v, &[0, 0, 0, 0], &[a, b, half, 1]);
        let x1 = op.f.reshape(&x1, &[a, b, half]);
        let x2 = op.f.slice(&v, &[0, 0, 0, 1], &[a, b, half, 2]);
        let x2 = op.f.reshape(&x2, &[a, b, half]);
        let c = op.f.bcast(cos, &[a, b, half], &[1, 2]);
        let s = op.f.bcast(sin, &[a, b, half], &[1, 2]);
        let t1 = op.f.mul(&x1, &c);
        let t2 = op.f.mul(&x2, &s);
        let y1 = op.f.sub(&t1, &t2);
        let t3 = op.f.mul(&x1, &s);
        let t4 = op.f.mul(&x2, &c);
        let y2 = op.f.add(&t3, &t4);
        let y1 = op.f.reshape(&y1, &[a, b, half, 1]);
        let y2 = op.f.reshape(&y2, &[a, b, half, 1]);
        let y = op.f.concat(&[&y1, &y2], 3);
        op.f.reshape(&y, &[a, b, hd])
    }

    /// `[heads, width]` elements at `off + h·stride` (runtime `off`) of a
    /// flat value `x` of length `len`, f32.
    fn strided_read(
        op: &mut Op<'_>,
        x: &V,
        off: &V,
        heads: usize,
        stride: usize,
        width: usize,
    ) -> V {
        assert!(stride >= width, "head stride {stride} under width {width}");
        let p = op.f.pad(x, &[0], &[stride]);
        let w = op.f.dslice(&p, &[off], &[heads * stride]);
        let w = op.f.reshape(&w, &[heads, stride]);
        op.f.slice(&w, &[0, 0], &[heads, width])
    }

    /// Write `v` `[heads, width]` at `off + h·stride` of buffer `b`.
    fn strided_write<'a>(op: &mut Op<'a>, b: &'a TpuBuf, off: &V, stride: usize, v: &V) {
        let (heads, width) = (v.shape[0], v.shape[1]);
        assert!(stride >= width);
        let (len, ty) = b.meta();
        let old = op.raw(b);
        let p = op.f.pad(&old, &[0], &[stride]);
        let w = op.f.dslice(&p, &[off], &[heads * stride]);
        let w = op.f.reshape(&w, &[heads, stride]);
        let v = match (v.ty, ty) {
            (a, b) if a == b => v.clone(),
            (Ty::F32, Ty::U32) => op.f.bitcast(v, Ty::U32),
            (_, t) => op.f.convert(v, t),
        };
        let z = op.zero_i();
        let w = op.f.dus(&w, &v, &[&z, &z]);
        let w = op.f.reshape(&w, &[heads * stride]);
        let p = op.f.dus(&p, &w, &[off]);
        let new = op.f.prefix(&p, len);
        op.store(b, &new);
    }

    /// Softmax attention of `q` rows `[r0, r0 + c)` (runtime) of every head
    /// against `k`, `v` (`[heads, sk, d]` after taking the first `sk` of
    /// `stride` rows per head), written as `[c, heads·d]` rows of `out`.
    #[allow(clippy::too_many_arguments)]
    fn attention_chunks(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        stride: usize,
        d: usize,
        out: &TpuBuf,
    ) {
        if sq == 0 {
            return;
        }
        let per_row = heads * sk.max(1) * 4 * 2;
        let chunk = (self.attn_bytes / per_row).clamp(1, sq);
        let chunk = if chunk >= 8 { chunk / 8 * 8 } else { chunk };
        let mut r0 = 0;
        while r0 < sq {
            let c = chunk.min(sq - r0);
            let mut op = self.op("attention");
            let qv = op.raw(q);
            let qv = op.f.prefix(&qv, heads * sq * d);
            let qv = op.f.reshape(&qv, &[heads, sq, d]);
            let offs = op.ints(&[r0, r0 * heads * d]);
            let z = op.zero_i();
            let qc = op.f.dslice(&qv, &[&z, &offs[0], &z], &[heads, c, d]);
            fn kv<'a>(
                op: &mut Op<'a>,
                b: &'a TpuBuf,
                heads: usize,
                stride: usize,
                sk: usize,
                d: usize,
            ) -> V {
                let x = op.raw(b);
                let x = op.f.prefix(&x, heads * stride * d);
                let x = op.f.reshape(&x, &[heads, stride, d]);
                op.f.slice(&x, &[0, 0, 0], &[heads, sk, d])
            }
            let kk = kv(&mut op, k, heads, stride, sk, d);
            let vv = kv(&mut op, v, heads, stride, sk, d);
            let (qa, ka) = op.mm_pair(&qc, &kk);
            let s = op.f.dot(&qa, &ka, (&[0], &[0]), (&[2], &[2]), op.highest);
            let s = op.f.mul_c(&s, 1.0 / (d as f32).sqrt() as f64);
            let m = op.f.rmax(&s, &[2]);
            let m = op.f.bcast(&m, &[heads, c, sk], &[0, 1]);
            let e = op.f.sub(&s, &m);
            let p = op.f.exp(&e);
            let den = op.f.sum(&p, &[2]);
            let pa = op.f.convert(&p, vv.ty);
            let (pa, va) = op.mm_pair(&pa, &vv);
            let o = op.f.dot(&pa, &va, (&[0], &[0]), (&[2], &[1]), op.highest);
            let den = op.f.bcast(&den, &[heads, c, d], &[0, 1]);
            let o = op.f.div(&o, &den);
            let o = op.f.transpose(&o, &[1, 0, 2]);
            op.write_at(out, Some(&offs[1]), &o);
            self.run(op);
            r0 += c;
        }
    }
}

impl Backend for Tpu {
    type Buf = TpuBuf;
    type Vsa = VsaSpec;
    type Weight = TpuWeight;

    fn name(&self) -> String {
        let act = if self.act == Ty::F32 { "f32" } else { "bf16" };
        format!("tpu ({}, {act} activations)", self.desc)
    }

    fn alloc(&self, len: usize) -> TpuBuf {
        self.zeros(len, self.act)
    }
    fn upload(&self, data: &[f32]) -> TpuBuf {
        self.upload_ty(data, self.act)
    }
    fn upload_table(&self, data: &[f32]) -> TpuBuf {
        self.upload_ty(data, Ty::F32)
    }
    fn alloc_words(&self, n: usize) -> TpuBuf {
        self.zeros(n, Ty::U32)
    }
    fn upload_words(&self, words: &[u32]) -> TpuBuf {
        let w: Vec<f32> = words.iter().map(|&w| f32::from_bits(w)).collect();
        self.upload_ty(if w.is_empty() { &[0.0][..] } else { &w }, Ty::U32)
    }

    fn write(&self, buf: &TpuBuf, data: &[f32]) {
        if data.is_empty() {
            return;
        }
        let (len, ty) = buf.meta();
        assert!(data.len() <= len, "write past the buffer");
        if data.len() == len {
            buf.0.lock().unwrap().h = self.dev.upload(&to_bytes(data, ty), ty, &[len]);
            return;
        }
        let src = self.upload_ty(data, ty);
        let mut op = self.op("write");
        let v = op.raw(&src);
        let old = op.raw(buf);
        let z = op.zero_i();
        let new = op.f.dus(&old, &v, &[&z]);
        op.store(buf, &new);
        self.run(op);
    }

    fn download(&self, buf: &TpuBuf) -> Vec<f32> {
        let s = buf.0.lock().unwrap();
        if s.len == 0 {
            return Vec::new();
        }
        let b = self.dev.download(&s.h, s.len * bytes_of(s.ty));
        from_bytes(&b, s.ty)
    }

    fn buf_len(&self, buf: &TpuBuf) -> usize {
        buf.meta().0
    }

    fn copy(&self, src: &TpuBuf, so: usize, dst: &TpuBuf, d: usize, len: usize) {
        if len == 0 {
            return;
        }
        let (sty, dty) = (src.meta().1, dst.meta().1);
        let mut op = self.op("copy");
        let s = op.raw(src);
        let offs = op.ints(&[so, d]);
        let part = op.f.dslice(&s, &[&offs[0]], &[len]);
        let part = match (sty, dty) {
            (a, b) if a == b => part,
            (Ty::U32, _) => {
                let f = op.f.bitcast(&part, Ty::F32);
                op.f.convert(&f, dty)
            }
            (_, Ty::U32) => {
                let f = op.f.convert(&part, Ty::F32);
                op.f.bitcast(&f, Ty::U32)
            }
            (_, t) => op.f.convert(&part, t),
        };
        let old = op.raw(dst);
        let new = op.f.dus(&old, &part, &[&offs[1]]);
        op.store(dst, &new);
        self.run(op);
    }

    fn weight(&self, data: &[f32], rows: usize, cols: usize) -> TpuWeight {
        assert_eq!(data.len(), rows * cols, "weight shape");
        TpuWeight {
            h: self
                .dev
                .upload(&to_bytes(data, self.wty), self.wty, &[rows, cols]),
            rows,
            cols,
            ty: self.wty,
            host: None,
        }
    }
    fn weight_q8(&self, q: &Q8) -> TpuWeight {
        self.weight(&q.dequantize(), q.rows, q.cols)
    }
    fn weight_q4(&self, q: &Q4) -> TpuWeight {
        self.weight(&q.dequantize(), q.rows, q.cols)
    }
    fn weight_mxfp8(&self, q: &Mxfp8) -> TpuWeight {
        TpuWeight {
            host: Some(self.cpu.weight_mxfp8(q)),
            ..self.weight(&q.dequantize(), q.rows, q.cols)
        }
    }
    fn weight_nvfp4(&self, q: &Nvfp4) -> TpuWeight {
        TpuWeight {
            host: q.act4.then(|| self.cpu.weight_nvfp4(q)),
            ..self.weight(&q.dequantize(), q.rows, q.cols)
        }
    }

    fn sync(&self) {
        self.dev.sync();
    }

    fn profile_report(&self) -> Option<String> {
        let s = self.stats.lock().unwrap();
        let mut r = format!(
            "tpu: {} programs compiled in {:.2} s\n",
            s.compiles, s.compile_secs
        );
        for (k, n) in &s.runs {
            r.push_str(&format!("  {k:<20} {n:>8} runs\n"));
        }
        for (k, n) in &s.host {
            r.push_str(&format!("  {k:<20} {n:>8} on the host (CPU reference)\n"));
        }
        Some(r)
    }
    fn profile_reset(&self) {
        let mut s = self.stats.lock().unwrap();
        s.runs.clear();
        s.host.clear();
    }

    fn linear(
        &self,
        x: &TpuBuf,
        x_row: usize,
        rows: usize,
        w: &TpuWeight,
        bias: Option<&TpuBuf>,
        act: Act,
        y: &TpuBuf,
        y_row: usize,
    ) {
        if rows == 0 {
            return;
        }
        if let Some(cw) = &w.host {
            let mut bufs = vec![x, y];
            if let Some(b) = bias {
                bufs.push(b);
            }
            self.host("linear (8/4-bit act)", &bufs, &[1], |cpu, c| {
                cpu.linear(&c[0], x_row, rows, cw, c.get(2), act, &c[1], y_row)
            });
            return;
        }
        let (k, n) = (w.cols, w.rows);
        let mut op = self.op("linear");
        let xv = op.raw(x);
        let offs = op.ints(&[x_row * k, y_row * n]);
        let xs = op.f.dslice(&xv, &[&offs[0]], &[rows * k]);
        let xs = op.f.reshape(&xs, &[rows, k]);
        let wv = op.weight(w);
        let (xa, wa) = op.mm_pair(&xs, &wv);
        let mut o = op.f.dot(&xa, &wa, (&[], &[]), (&[1], &[1]), op.highest);
        if let Some(b) = bias {
            let b = op.view(b, &[n]);
            let b = op.f.bcast(&b, &[rows, n], &[1]);
            o = op.f.add(&o, &b);
        }
        if act == Act::GeluTanh {
            // 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))
            let x3 = op.f.mul(&o, &o);
            let x3 = op.f.mul(&x3, &o);
            let t = op.f.mul_c(&x3, 0.044715);
            let t = op.f.add(&o, &t);
            let t = op.f.mul_c(&t, 0.797_884_6);
            let t = op.f.tanh(&t);
            let t = op.f.add_c(&t, 1.0);
            let h = op.f.mul_c(&o, 0.5);
            o = op.f.mul(&h, &t);
        }
        op.write_at(y, Some(&offs[1]), &o);
        self.run(op);
    }

    fn layer_norm(
        &self,
        x: &TpuBuf,
        rows: usize,
        dim: usize,
        norm: NormKind<'_, TpuBuf>,
        mods: &TpuBuf,
        layout: ModLayout,
        eps: f32,
        out: &TpuBuf,
    ) {
        if rows == 0 {
            return;
        }
        let mut op = self.op("layer_norm");
        let xv = op.view(x, &[rows, dim]);
        let m = match norm {
            NormKind::Mod { .. } => Some(op.f32(mods)),
            NormKind::Affine { .. } => None,
        };
        let y = Self::norm(
            &mut op,
            &xv,
            rows,
            dim,
            norm,
            m.as_ref().map(|m| (m, layout)),
            eps,
        );
        op.write_at(out, None, &y);
        self.run(op);
    }

    fn residual_norm(
        &self,
        h: &TpuBuf,
        a: &TpuBuf,
        rows: usize,
        dim: usize,
        mods: &TpuBuf,
        layout: ModLayout,
        gate: Option<usize>,
        norm: NormKind<'_, TpuBuf>,
        eps: f32,
        normed: &TpuBuf,
    ) {
        if rows == 0 {
            return;
        }
        let mut op = self.op("residual_norm");
        let hv = op.view(h, &[rows, dim]);
        let av = op.view(a, &[rows, dim]);
        let m = op.f32(mods);
        let add = match gate {
            Some(g) => {
                let gv = Self::mod_rows(&mut op, &m, layout, rows, dim, g);
                op.f.mul(&av, &gv)
            }
            None => av,
        };
        let hn = op.f.add(&hv, &add);
        let y = Self::norm(&mut op, &hn, rows, dim, norm, Some((&m, layout)), eps);
        op.write_at(h, None, &hn);
        op.write_at(normed, None, &y);
        self.run(op);
    }

    fn gate_residual(
        &self,
        h: &TpuBuf,
        a: &TpuBuf,
        rows: usize,
        dim: usize,
        mods: &TpuBuf,
        layout: ModLayout,
        gate: usize,
    ) {
        if rows == 0 {
            return;
        }
        let mut op = self.op("gate_residual");
        let hv = op.view(h, &[rows, dim]);
        let av = op.view(a, &[rows, dim]);
        let m = op.f32(mods);
        let gv = Self::mod_rows(&mut op, &m, layout, rows, dim, gate);
        let t = op.f.mul(&av, &gv);
        let hn = op.f.add(&hv, &t);
        op.write_at(h, None, &hn);
        self.run(op);
    }

    fn lincomb(&self, out: &TpuBuf, terms: &[(f32, &TpuBuf)], n: usize) {
        assert!(
            !terms.is_empty() && terms.len() <= 4,
            "lincomb takes 1 to 4 terms"
        );
        if n == 0 {
            return;
        }
        let mut op = self.op("lincomb");
        let cs: Vec<f32> = terms.iter().map(|t| t.0).collect();
        let c = op.floats(&cs);
        let mut acc: Option<V> = None;
        for (i, (_, b)) in terms.iter().enumerate() {
            let v = op.view(b, &[n]);
            let ci = op.f.bscalar(&c[i], &[n]);
            let t = op.f.mul(&ci, &v);
            acc = Some(match acc {
                None => t,
                Some(a) => op.f.add(&a, &t),
            });
        }
        op.write_at(out, None, &acc.unwrap());
        self.run(op);
    }

    fn head_split(
        &self,
        src: &TpuBuf,
        rows: usize,
        stride: usize,
        col_off: usize,
        heads: usize,
        hd: usize,
        rms_w: Option<&TpuBuf>,
        rope: Option<(&TpuBuf, &TpuBuf)>,
        eps: f32,
        out: &TpuBuf,
    ) {
        if rows == 0 {
            return;
        }
        let width = heads * hd;
        let mut op = self.op("head_split");
        let x = op.view(src, &[rows, stride]);
        let mut x = op.f.slice(&x, &[0, col_off], &[rows, col_off + width]);
        if let Some(w) = rms_w {
            let sq = op.f.mul(&x, &x);
            let ms = op.f.sum(&sq, &[1]);
            let ms = op.f.div_c(&ms, width as f64);
            let ms = op.f.add_c(&ms, eps as f64);
            let sd = op.f.sqrt(&ms);
            let one = op.f.splat_like(&sd, 1.0);
            let inv = op.f.div(&one, &sd);
            let inv = op.f.bcast(&inv, &[rows, width], &[0]);
            let w = op.view(w, &[width]);
            let w = op.f.bcast(&w, &[rows, width], &[1]);
            let t = op.f.mul(&x, &inv);
            x = op.f.mul(&t, &w);
        }
        let mut v = op.f.reshape(&x, &[rows, heads, hd]);
        v = op.f.transpose(&v, &[1, 0, 2]);
        if let Some((c, s)) = rope {
            let c = op.view(c, &[rows, hd / 2]);
            let s = op.view(s, &[rows, hd / 2]);
            v = Self::rope(&mut op, &v, &c, &s);
        }
        op.write_at(out, None, &v);
        self.run(op);
    }

    fn attention(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        out: &TpuBuf,
    ) {
        self.attention_chunks(q, k, v, heads, sq, sk, sk, d, out);
    }

    fn kv_caps(&self, _head_dim: usize) -> (bool, bool) {
        (true, false)
    }

    fn kv_store(
        &self,
        src: &TpuBuf,
        n: usize,
        from: usize,
        len: usize,
        heads: usize,
        d: usize,
        dst: &TpuBuf,
        dst_row: usize,
        stride: usize,
        half: bool,
    ) {
        assert!(!half, "tpu: no 16-bit K/V cache (kv_caps)");
        if len == 0 {
            return;
        }
        let mut op = self.op("kv_store");
        let s = op.raw(src);
        let s = op.f.prefix(&s, heads * n * d);
        let s = op.f.reshape(&s, &[heads, n, d]);
        let offs = op.ints(&[from, dst_row]);
        let z = op.zero_i();
        let part = op.f.dslice(&s, &[&z, &offs[0], &z], &[heads, len, d]);
        let (dlen, _) = dst.meta();
        let old = op.raw(dst);
        let region = op.f.prefix(&old, heads * stride * d);
        let region = op.f.reshape(&region, &[heads, stride, d]);
        let part = op.f.convert(&part, region.ty);
        let region = op.f.dus(&region, &part, &[&z, &offs[1], &z]);
        let region = op.f.reshape(&region, &[heads * stride * d]);
        let new = if heads * stride * d == dlen {
            region
        } else {
            op.f.dus(&old, &region, &[&z])
        };
        op.store(dst, &new);
        self.run(op);
    }

    fn attention_kv(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        stride: usize,
        d: usize,
        half: bool,
        out: &TpuBuf,
    ) {
        assert!(!half, "tpu: no 16-bit K/V cache (kv_caps)");
        self.attention_chunks(q, k, v, heads, sq, sk, stride, d, out);
    }

    fn kv4_store(
        &self,
        src: &TpuBuf,
        n: usize,
        blk: (usize, usize),
        from: usize,
        len: usize,
        heads: usize,
        d: usize,
        dst: &TpuBuf,
        dst_row: usize,
        stride: usize,
    ) {
        self.host("kv4_store", &[src, dst], &[1], |cpu, c| {
            cpu.kv4_store(&c[0], n, blk, from, len, heads, d, &c[1], dst_row, stride)
        });
    }

    fn kv4_load(
        &self,
        src: &TpuBuf,
        heads: usize,
        d: usize,
        stride: usize,
        row: usize,
        len: usize,
        dst: &TpuBuf,
        dst_row: usize,
        dst_stride: usize,
    ) {
        self.host("kv4_load", &[src, dst], &[1], |cpu, c| {
            cpu.kv4_load(
                &c[0], heads, d, stride, row, len, &c[1], dst_row, dst_stride,
            )
        });
    }

    fn kv_tri_scores(
        &self,
        k: &TpuBuf,
        heads: usize,
        stride: usize,
        d: usize,
        half: bool,
        row0: usize,
        rows: usize,
        stats: &TpuBuf,
        stats_off: usize,
        omega: &TpuBuf,
        g: &longlive_core::triattn::TriScore,
        out: &TpuBuf,
        out_off: usize,
    ) {
        self.host("kv_tri_scores", &[k, stats, omega, out], &[3], |cpu, c| {
            cpu.kv_tri_scores(
                &c[0], heads, stride, d, half, row0, rows, &c[1], stats_off, &c[2], g, &c[3],
                out_off,
            )
        });
    }

    fn kv_gather(
        &self,
        src: &TpuBuf,
        heads: usize,
        stride: usize,
        d: usize,
        half: bool,
        keep: &TpuBuf,
        keep_off: usize,
        n: usize,
        dst: &TpuBuf,
    ) {
        self.host("kv_gather", &[src, keep, dst], &[2], |cpu, c| {
            cpu.kv_gather(&c[0], heads, stride, d, half, &c[1], keep_off, n, &c[2])
        });
    }

    fn attention_qk8(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        pv8: bool,
        out: &TpuBuf,
    ) {
        self.host("attention_qk8", &[q, k, v, out], &[3], |cpu, c| {
            cpu.attention_qk8(&c[0], &c[1], &c[2], heads, sq, sk, d, pv8, &c[3])
        });
    }

    fn attention_kv_qk8(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        heads: usize,
        sq: usize,
        sk: usize,
        stride: usize,
        d: usize,
        half: bool,
        pv8: bool,
        out: &TpuBuf,
    ) {
        self.host("attention_kv_qk8", &[q, k, v, out], &[3], |cpu, c| {
            cpu.attention_kv_qk8(
                &c[0], &c[1], &c[2], heads, sq, sk, stride, d, half, pv8, &c[3],
            )
        });
    }

    fn vsa_prepare(&self, spec: &VsaSpec) -> VsaSpec {
        spec.clone()
    }

    fn vsa_attention(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        gate: &TpuBuf,
        spec: &VsaSpec,
        out: &TpuBuf,
    ) {
        self.host("vsa_attention", &[q, k, v, gate, out], &[4], |cpu, c| {
            cpu.vsa_attention(&c[0], &c[1], &c[2], &c[3], spec, &c[4])
        });
    }

    fn patchify(
        &self,
        latent: &TpuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        p: usize,
        out: &TpuBuf,
    ) {
        let (gh, gw) = (h / p, w / p);
        let mut op = self.op("patchify");
        let x = op.view(latent, &[c, t, h, w]);
        let x = op.f.slice(&x, &[0, 0, 0, 0], &[c, t, gh * p, gw * p]);
        let x = op.f.reshape(&x, &[c, t, gh, p, gw, p]);
        let x = op.f.transpose(&x, &[1, 2, 4, 0, 3, 5]);
        op.write_at(out, None, &x);
        self.run(op);
    }

    fn unpatchify(
        &self,
        x: &TpuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        p: usize,
        out: &TpuBuf,
    ) {
        let (gh, gw) = (h / p, w / p);
        assert!(gh * p == h && gw * p == w, "unpatchify: {h}x{w} by {p}");
        let mut op = self.op("unpatchify");
        let v = op.view(x, &[t, gh, gw, p, p, c]);
        let v = op.f.transpose(&v, &[5, 0, 1, 3, 2, 4]);
        op.write_at(out, None, &v);
        self.run(op);
    }

    fn dmd_step(
        &self,
        x: &TpuBuf,
        v: &TpuBuf,
        noise: Option<&TpuBuf>,
        sigma_t: f32,
        sigma_next: f32,
        n: usize,
    ) {
        if n == 0 {
            return;
        }
        let mut op = self.op("dmd_step");
        let s = op.floats(&[sigma_t, 1.0 - sigma_next, sigma_next]);
        let xv = op.view(x, &[n]);
        let vv = op.view(v, &[n]);
        let st = op.f.bscalar(&s[0], &[n]);
        let t = op.f.mul(&st, &vv);
        let mut x0 = op.f.sub(&xv, &t);
        if let Some(e) = noise {
            let ev = op.view(e, &[n]);
            let a = op.f.bscalar(&s[1], &[n]);
            let b = op.f.bscalar(&s[2], &[n]);
            let t1 = op.f.mul(&a, &x0);
            let t2 = op.f.mul(&b, &ev);
            x0 = op.f.add(&t1, &t2);
        }
        op.write_at(x, None, &x0);
        self.run(op);
    }

    fn rope_heads(
        &self,
        src: &TpuBuf,
        src_off: usize,
        src_stride: usize,
        dst: &TpuBuf,
        dst_off: usize,
        dst_stride: usize,
        heads: usize,
        rows: usize,
        hd: usize,
        rope: (&TpuBuf, &TpuBuf),
    ) {
        if rows == 0 || heads == 0 {
            return;
        }
        let width = rows * hd;
        let mut op = self.op("rope_heads");
        let offs = op.ints(&[src_off, dst_off]);
        let s = op.f32(src);
        let x = Self::strided_read(&mut op, &s, &offs[0], heads, src_stride, width);
        let x = op.f.reshape(&x, &[heads, rows, hd]);
        let c = op.view(rope.0, &[rows, hd / 2]);
        let sn = op.view(rope.1, &[rows, hd / 2]);
        let y = Self::rope(&mut op, &x, &c, &sn);
        let y = op.f.reshape(&y, &[heads, width]);
        Self::strided_write(&mut op, dst, &offs[1], dst_stride, &y);
        self.run(op);
    }

    fn kv_ema(
        &self,
        buf: &TpuBuf,
        heads: usize,
        head_stride: usize,
        hd: usize,
        src_row: usize,
        src_rows: usize,
        dst_row: usize,
        frame_rows: usize,
        alphas: [f32; 2],
    ) {
        assert!(
            src_row + src_rows <= dst_row || dst_row + 2 * frame_rows <= src_row,
            "kv_ema: source and memory rows overlap"
        );
        if src_rows == 0 {
            return;
        }
        let mut op = self.op("kv_ema");
        let b = op.f32(buf);
        let offs = op.ints(&[src_row * hd, dst_row * hd]);
        let src = Self::strided_read(&mut op, &b, &offs[0], heads, head_stride, src_rows * hd);
        let src = op.f.reshape(&src, &[heads, src_rows, hd]);
        let m = op.f.sum(&src, &[1]);
        let m = op.f.div_c(&m, src_rows as f64);
        let a = op.floats(&[alphas[0], 1.0 - alphas[0], alphas[1], 1.0 - alphas[1]]);
        let dst = Self::strided_read(
            &mut op,
            &b,
            &offs[1],
            heads,
            head_stride,
            2 * frame_rows * hd,
        );
        let dst = op.f.reshape(&dst, &[heads, 2, frame_rows, hd]);
        let shape = [heads, 2, frame_rows, hd];
        let mb = op.f.bcast(&m, &shape, &[0, 3]);
        // Per memory frame i: alphas[i]·m + (1 − alphas[i])·x.
        let al = op.f.reshape(&a[0], &[1]);
        let a2 = op.f.reshape(&a[2], &[1]);
        let al = op.f.concat(&[&al, &a2], 0);
        let om = op.f.reshape(&a[1], &[1]);
        let o2 = op.f.reshape(&a[3], &[1]);
        let om = op.f.concat(&[&om, &o2], 0);
        let al = op.f.bcast(&al, &shape, &[1]);
        let om = op.f.bcast(&om, &shape, &[1]);
        let t1 = op.f.mul(&al, &mb);
        let t2 = op.f.mul(&om, &dst);
        let y = op.f.add(&t1, &t2);
        let y = op.f.reshape(&y, &[heads, 2 * frame_rows * hd]);
        Self::strided_write(&mut op, buf, &offs[1], head_stride, &y);
        self.run(op);
    }

    fn conv2d(
        &self,
        a: &TpuBuf,
        b: Option<&TpuBuf>,
        s: &ConvShape,
        w: &TpuWeight,
        bias: Option<&TpuBuf>,
        ep: ConvEpilogue<'_, TpuBuf>,
        out: &TpuBuf,
    ) {
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()), "conv2d weight shape");
        assert!(
            !matches!(ep, ConvEpilogue::Add(_)),
            "Add is a conv3d epilogue"
        );
        let (oh, ow) = s.out_hw();
        let f = s.frames;
        let mut op = self.op("conv2d");
        fn load<'a>(op: &mut Op<'a>, buf: &'a TpuBuf, c: usize, s: &ConvShape) -> V {
            let (f, (oh, ow)) = (s.frames, s.out_hw());
            let v = op.raw(buf);
            let v = op.f.prefix(&v, f * c * s.h * s.w);
            let v = op.f.reshape(&v, &[f, c, s.h, s.w]);
            if s.upsample {
                let v = op.f.bcast(&v, &[f, c, s.h, 2, s.w, 2], &[0, 1, 2, 4]);
                op.f.reshape(&v, &[f, c, oh, ow])
            } else {
                v
            }
        }
        let mut x = load(&mut op, a, s.cin_a, s);
        if let Some(b) = b {
            let xb = load(&mut op, b, s.cin_b, s);
            x = op.f.concat(&[&x, &xb], 1);
        }
        let wv = op.weight(w);
        let wv = op.f.reshape(&wv, &[s.cout, s.cin(), s.k, s.k]);
        let (xa, wa) = op.mm_pair(&x, &wv);
        let p = s.k / 2;
        let mut y = op.f.conv(
            &xa,
            &wa,
            "b, f, 0, 1",
            &[f, s.cout, oh, ow],
            &[1, 1],
            &[(p, p), (p, p)],
            op.highest,
        );
        let shape = [f, s.cout, oh, ow];
        if let Some(bias) = bias {
            let bv = op.view(bias, &[s.cout]);
            let bv = op.f.bcast(&bv, &shape, &[1]);
            y = op.f.add(&y, &bv);
        }
        y = match ep {
            ConvEpilogue::None => y,
            ConvEpilogue::Relu => {
                let z = op.f.splat_like(&y, 0.0);
                op.f.max(&y, &z)
            }
            ConvEpilogue::AddRelu(r) => {
                let r = op.view(r, &shape);
                let t = op.f.add(&y, &r);
                let z = op.f.splat_like(&t, 0.0);
                op.f.max(&t, &z)
            }
            ConvEpilogue::Prelu(sl) => {
                let sl = op.view(sl, &[s.cout]);
                let sl = op.f.bcast(&sl, &shape, &[1]);
                let neg = op.f.mul(&y, &sl);
                let z = op.f.splat_like(&y, 0.0);
                let lt = op.f.cmp(Cmp::Lt, &y, &z);
                op.f.select(&lt, &neg, &y)
            }
            ConvEpilogue::Add(_) => unreachable!(),
        };
        op.write_at(out, None, &y);
        self.run(op);
    }

    fn conv3d(
        &self,
        x: &TpuBuf,
        s: &Conv3dShape,
        w: &TpuWeight,
        bias: Option<&TpuBuf>,
        ep: ConvEpilogue<'_, TpuBuf>,
        out: &TpuBuf,
    ) {
        assert!(
            !matches!(ep, ConvEpilogue::Prelu(_)),
            "PReLU is a conv2d epilogue"
        );
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()), "conv3d weight shape");
        let (ot, oh, ow) = s.out_dims();
        let (kt, kh, kw) = s.k;
        let mut op = self.op("conv3d");
        let xv = op.raw(x);
        let xv = op.f.prefix(&xv, s.in_len());
        let xv = op.f.reshape(&xv, &[1, s.t, s.cin, s.h, s.w]);
        let wv = op.weight(w);
        let wv = op.f.reshape(&wv, &[s.cout, s.cin, kt, kh, kw]);
        let (xa, wa) = op.mm_pair(&xv, &wv);
        let out_shape = [1, ot, s.cout, oh, ow];
        let mut y = op.f.conv(
            &xa,
            &wa,
            "b, 0, f, 1, 2",
            &out_shape,
            &[s.stride.0, s.stride.1, s.stride.2],
            &[s.pad_t, s.pad_h, s.pad_w],
            op.highest,
        );
        if let Some(bias) = bias {
            let bv = op.view(bias, &[s.cout]);
            let bv = op.f.bcast(&bv, &out_shape, &[2]);
            y = op.f.add(&y, &bv);
        }
        y = match ep {
            ConvEpilogue::None => y,
            ConvEpilogue::Relu => {
                let z = op.f.splat_like(&y, 0.0);
                op.f.max(&y, &z)
            }
            ConvEpilogue::AddRelu(r) => {
                let r = op.view(r, &out_shape);
                let t = op.f.add(&y, &r);
                let z = op.f.splat_like(&t, 0.0);
                op.f.max(&t, &z)
            }
            ConvEpilogue::Add(r) => {
                let r = op.view(r, &out_shape);
                op.f.add(&y, &r)
            }
            ConvEpilogue::Prelu(_) => unreachable!(),
        };
        op.write_at(out, None, &y);
        self.run(op);
    }

    fn channel_norm(
        &self,
        x: &TpuBuf,
        t: usize,
        c: usize,
        hw: usize,
        gamma: Option<&TpuBuf>,
        eps: f32,
        silu: bool,
        out: &TpuBuf,
    ) {
        let shape = [t, c, hw];
        let mut op = self.op("channel_norm");
        let xv = op.view(x, &shape);
        let sq = op.f.mul(&xv, &xv);
        let q = op.f.sum(&sq, &[1]);
        let q = op.f.div_c(&q, c as f64);
        let q = op.f.add_c(&q, eps as f64);
        let sd = op.f.sqrt(&q);
        let one = op.f.splat_like(&sd, 1.0);
        let inv = op.f.div(&one, &sd);
        let inv = op.f.bcast(&inv, &shape, &[0, 2]);
        let mut y = op.f.mul(&xv, &inv);
        if let Some(g) = gamma {
            let g = op.view(g, &[c]);
            let g = op.f.bcast(&g, &shape, &[1]);
            y = op.f.mul(&y, &g);
        }
        if silu {
            let n = op.f.neg(&y);
            let e = op.f.exp(&n);
            let d = op.f.add_c(&e, 1.0);
            y = op.f.div(&y, &d);
        }
        op.write_at(out, None, &y);
        self.run(op);
    }

    fn avg_down3d(
        &self,
        x: &TpuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        stride: (usize, usize, usize),
        group: usize,
        add: Option<&TpuBuf>,
        out: &TpuBuf,
    ) {
        let (st, sh, sw) = stride;
        let front = avg_down_pad(t, st);
        assert!(
            h.is_multiple_of(sh) && w.is_multiple_of(sw),
            "avg_down3d: {h}x{w} by {sh}x{sw}"
        );
        let full = c * st * sh * sw;
        assert!(
            group > 0 && full.is_multiple_of(group),
            "avg_down3d group {group}"
        );
        let (co, ot, oh, ow) = (full / group, (front + t) / st, h / sh, w / sw);
        let mut op = self.op("avg_down3d");
        let xv = op.view(x, &[t, c, h, w]);
        let xv = op.f.pad(&xv, &[front, 0, 0, 0], &[0, 0, 0, 0]);
        let xv = op.f.reshape(&xv, &[ot, st, c, oh, sh, ow, sw]);
        let xv = op.f.transpose(&xv, &[0, 2, 1, 4, 6, 3, 5]);
        let xv = op.f.reshape(&xv, &[ot, co, group, oh, ow]);
        let sum = op.f.sum(&xv, &[2]);
        let mut y = op.f.div_c(&sum, group as f64);
        if let Some(a) = add {
            let a = op.view(a, &[ot, co, oh, ow]);
            y = op.f.add(&y, &a);
        }
        op.write_at(out, None, &y);
        self.run(op);
    }

    fn dup_up3d(
        &self,
        x: &TpuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        stride: (usize, usize, usize),
        repeats: usize,
        drop_front: usize,
        add: Option<&TpuBuf>,
        out: &TpuBuf,
    ) {
        let (st, sh, sw) = stride;
        let (co, ot, oh, ow) = dup_up_dims(c, t, h, w, stride, repeats, drop_front);
        let mut op = self.op("dup_up3d");
        let xv = op.view(x, &[t, c, h, w]);
        let xv = op.f.bcast(&xv, &[t, c, repeats, h, w], &[0, 1, 3, 4]);
        let xv = op.f.reshape(&xv, &[t, co, st, sh, sw, h, w]);
        let xv = op.f.transpose(&xv, &[0, 2, 1, 5, 3, 6, 4]);
        let xv = op.f.reshape(&xv, &[t * st, co, oh, ow]);
        let mut y =
            op.f.slice(&xv, &[drop_front, 0, 0, 0], &[t * st, co, oh, ow]);
        if let Some(a) = add {
            let a = op.view(a, &[ot, co, oh, ow]);
            y = op.f.add(&y, &a);
        }
        op.write_at(out, None, &y);
        self.run(op);
    }

    fn tanh_clamp(&self, x: &TpuBuf, n: usize, s: f32) {
        if n == 0 {
            return;
        }
        let mut op = self.op("tanh_clamp");
        let sv = op.floats(&[s]);
        let xv = op.view(x, &[n]);
        let sb = op.f.bscalar(&sv[0], &[n]);
        let q = op.f.div(&xv, &sb);
        let th = op.f.tanh(&q);
        let y = op.f.mul(&th, &sb);
        op.write_at(x, None, &y);
        self.run(op);
    }

    fn pack_rgba8(&self, src: &TpuBuf, base: Option<&TpuBuf>, s: &PackShape, out: &TpuBuf) {
        let (h, w, p, d) = (s.h, s.w, s.p, s.down);
        let (oh, ow) = s.out_hw();
        let (fr, total) = (s.frames, s.frames + s.skip);
        if fr == 0 {
            return;
        }
        let (hh, ww) = (h * p, w * p);
        let mut op = self.op("pack_rgba8");
        let v = op.view(src, &[total, 3, p, p, h, w]);
        let v =
            op.f.slice(&v, &[s.skip, 0, 0, 0, 0, 0], &[total, 3, p, p, h, w]);
        let v = op.f.transpose(&v, &[0, 1, 4, 2, 5, 3]);
        let mut v = op.f.reshape(&v, &[fr, 3, hh, ww]);
        if let Some(b) = base {
            let words = op.raw(b);
            let words = op.f.bitcast(&words, Ty::U32);
            let words = op.f.prefix(&words, total * h * w);
            let words = op.f.reshape(&words, &[total, h, w]);
            let words = op.f.slice(&words, &[s.skip, 0, 0], &[total, h, w]);
            let mut chans = Vec::new();
            for c in 0..3 {
                let sh = op.f.splat(Ty::U32, &[fr, h, w], (8 * c) as f64);
                let m = op.f.splat(Ty::U32, &[fr, h, w], 255.0);
                let x = op.f.shr(&words, &sh);
                let x = op.f.and(&x, &m);
                let x = op.f.convert(&x, Ty::F32);
                let x = op.f.div_c(&x, 255.0);
                chans.push(op.f.reshape(&x, &[fr, 1, h, w]));
            }
            let bv = op.f.concat(&[&chans[0], &chans[1], &chans[2]], 1);
            let bv = op.f.bcast(&bv, &[fr, 3, h, p, w, p], &[0, 1, 2, 4]);
            let bv = op.f.reshape(&bv, &[fr, 3, hh, ww]);
            v = op.f.add(&v, &bv);
        }
        let clamp = |op: &mut Op<'_>, x: &V| {
            let lo = op.f.splat_like(x, 0.0);
            let hi = op.f.splat_like(x, 1.0);
            let x = op.f.max(x, &lo);
            op.f.min(&x, &hi)
        };
        v = clamp(&mut op, &v);
        if d > 1 {
            let r = op.f.reshape(&v, &[fr, 3, oh, d, ow, d]);
            let sum = op.f.sum(&r, &[3, 5]);
            v = op.f.div_c(&sum, (d * d) as f64);
        }
        let v = clamp(&mut op, &v);
        let q = op.f.mul_c(&v, 255.0);
        let q = op.f.add_c(&q, 0.5);
        let q = op.f.convert(&q, Ty::U32);
        let mut word = op.f.splat(Ty::U32, &[fr, oh, ow], 0xff00_0000u32 as f64);
        for c in 0..3 {
            let qc = op.f.slice(&q, &[0, c, 0, 0], &[fr, c + 1, oh, ow]);
            let qc = op.f.reshape(&qc, &[fr, oh, ow]);
            let sh = op.f.splat(Ty::U32, &[fr, oh, ow], (8 * c) as f64);
            let qc = op.f.shl(&qc, &sh);
            word = op.f.or(&word, &qc);
        }
        op.write_at(out, None, &word);
        self.run(op);
    }

    fn unpack_rgba8(&self, src: &TpuBuf, frames: usize, plane: usize, out: &TpuBuf) {
        if frames * plane == 0 {
            return;
        }
        let mut op = self.op("unpack_rgba8");
        let words = op.raw(src);
        let words = op.f.bitcast(&words, Ty::U32);
        let words = op.f.prefix(&words, frames * plane);
        let words = op.f.reshape(&words, &[frames, 1, plane]);
        let mut chans = Vec::new();
        for c in 0..3 {
            let sh = op.f.splat(Ty::U32, &[frames, 1, plane], (8 * c) as f64);
            let m = op.f.splat(Ty::U32, &[frames, 1, plane], 255.0);
            let x = op.f.shr(&words, &sh);
            let x = op.f.and(&x, &m);
            let x = op.f.convert(&x, Ty::F32);
            chans.push(op.f.div_c(&x, 255.0));
        }
        let y = op.f.concat(&[&chans[0], &chans[1], &chans[2]], 1);
        op.write_at(out, None, &y);
        self.run(op);
    }
}
