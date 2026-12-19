//! Browser-only LongLive, over the actual LongLive causal rollout. No native
//! HTTP endpoint, no silent substitution of FastWan/Self-Forcing checkpoints.
#[cfg(target_arch = "wasm32")]
mod web {
    use js_sys::{Function, Object, Reflect, Uint8Array};
    use longlive_core::{
        Backend, Geometry, TaeConfig, WanConfig,
        plan::{Device, plan},
        quant::WeightQuant,
        weights::{SafetensorsDir, WeightSource},
    };
    use longlive_model::{CausalConfig, CausalRollout, TaeHv, WanDit, dit::DitBuilder};
    use longlive_wgpu::Wgpu;
    use std::{cell::{Cell, RefCell}, rc::Rc};
    use wasm_bindgen::prelude::*;

    #[derive(Clone, Copy)]
    enum Variant {
        LongLive,
        Infinity,
        LongLive2,
        Tiny,
    }
    impl Variant {
        fn parse(s: &str) -> Result<Self, JsValue> {
            match s {
                "longlive" => Ok(Self::LongLive),
                "longlive-infinity" => Ok(Self::Infinity),
                "longlive2" => Ok(Self::LongLive2),
                "tiny-longlive" => Ok(Self::Tiny),
                _ => Err(err("unsupported LongLive browser variant")),
            }
        }
        fn cfg(self) -> (WanConfig, TaeConfig, CausalConfig) {
            match self {
                Self::LongLive => (WanConfig::wan21_1_3b(), TaeConfig::taew2_1(), CausalConfig::longlive()),
                Self::Infinity => (WanConfig::wan21_1_3b(), TaeConfig::taew2_1(), CausalConfig::longlive_infinity()),
                Self::LongLive2 => (WanConfig::wan22_ti2v_5b(), TaeConfig::taew2_2(), CausalConfig::longlive2()),
                Self::Tiny => (WanConfig::tiny(), TaeConfig::tiny(), CausalConfig::longlive()),
            }
        }
    }

    fn err(e: impl std::fmt::Display) -> JsValue { JsValue::from_str(&e.to_string()) }
    struct Inner {
        be: Wgpu,
        cfg: WanConfig,
        tcfg: TaeConfig,
        causal: CausalConfig,
        builder: RefCell<Option<DitBuilder<Wgpu>>>,
        dit: RefCell<Option<WanDit<Wgpu>>>,
        tae: RefCell<Option<TaeHv<Wgpu>>>,
        busy: Cell<bool>,
        stop: Cell<bool>,
    }
    struct Busy<'a>(&'a Cell<bool>);
    impl Drop for Busy<'_> {
        fn drop(&mut self) { self.0.set(false); }
    }

    #[wasm_bindgen]
    pub struct Engine { inner: Rc<Inner> }

    /// ABI 1 uses one checkpoint already containing the LongLive LoRA and
    /// streamed as individual safetensors blocks; the caller must pin it.
    #[wasm_bindgen(js_name = createEngine)]
    pub async fn create_engine(variant: String) -> Result<Engine, JsValue> {
        let (cfg, tcfg, causal) = Variant::parse(&variant)?.cfg();
        let be = Wgpu::new_async().await.map_err(err)?;
        Ok(Engine { inner: Rc::new(Inner {
            be, builder: RefCell::new(Some(DitBuilder::new(cfg.clone(), WeightQuant::Native))),
            cfg, tcfg, causal, dit: RefCell::new(None), tae: RefCell::new(None),
            busy: Cell::new(false), stop: Cell::new(false),
        }) })
    }

    #[wasm_bindgen]
    impl Engine {
        #[wasm_bindgen(js_name = runtimeAbi)]
        pub fn runtime_abi(&self) -> u32 { 1 }
        pub fn adapter(&self) -> String { self.inner.be.adapter_info().name.clone() }
        pub fn limits(&self) -> String { self.inner.be.limits_text() }
        #[wasm_bindgen(js_name = maxBinding)]
        pub fn max_binding(&self) -> f64 { self.inner.be.max_binding() as f64 }
        pub fn layers(&self) -> usize { self.inner.cfg.layers }

        #[wasm_bindgen(js_name = addBlock)]
        pub fn add_block(&self, blob: Vec<u8>) -> Result<usize, JsValue> {
            if self.inner.busy.get() { return Err(err("generation in progress")); }
            let src = SafetensorsDir::from_bytes(blob).map_err(err)?;
            let mut b = self.inner.builder.borrow_mut();
            let builder = b.as_mut().ok_or_else(|| err("DiT already finalized"))?;
            builder.add_block(&self.inner.be, &src).map_err(err)?;
            Ok(builder.loaded())
        }

        #[wasm_bindgen(js_name = finishDit)]
        pub fn finish_dit(&self, blob: Vec<u8>) -> Result<(), JsValue> {
            if self.inner.busy.get() { return Err(err("generation in progress")); }
            let src = SafetensorsDir::from_bytes(blob).map_err(err)?;
            let builder = self.inner.builder.borrow_mut().take().ok_or_else(|| err("DiT already finalized"))?;
            *self.inner.dit.borrow_mut() = Some(builder.finish(&self.inner.be, &src).map_err(err)?);
            Ok(())
        }

        #[wasm_bindgen(js_name = loadTae)]
        pub fn load_tae(&self, blob: Vec<u8>) -> Result<(), JsValue> {
            if self.inner.busy.get() { return Err(err("generation in progress")); }
            let src = SafetensorsDir::from_bytes(blob).map_err(err)?;
            *self.inner.tae.borrow_mut() = Some(TaeHv::load(&self.inner.be, self.inner.tcfg.clone(), &src).map_err(err)?);
            Ok(())
        }

        pub fn stop(&self) { self.inner.stop.set(true); }

        /// One continuous causal rollout. A partial last latent block is
        /// generated whole, decoded whole, then trimmed to requested frames.
        /// No image-conditioned or external cache-restoration path is exposed.
        #[wasm_bindgen(js_name = generateLong)]
        pub fn generate_long(&self, embeds: Vec<u8>, width: usize, height: usize, frames: usize, seed: u32, on_event: Function) -> js_sys::Promise {
            let inner = self.inner.clone();
            if inner.busy.replace(true) {
                return js_sys::Promise::reject(&err("generation already in progress"));
            }
            inner.stop.set(false);
            wasm_bindgen_futures::future_to_promise(async move {
                let _busy = Busy(&inner.busy);
                let result = run(&inner, embeds, Geometry { width, height, frames }, seed as u64, &on_event).await;
                inner.be.trim_pool();
                result.map(|()| JsValue::UNDEFINED)
            })
        }
    }

    fn put(o: &Object, k: &str, v: &JsValue) -> Result<(), JsValue> {
        Reflect::set(o, &JsValue::from_str(k), v).map(|_| ())
    }
    fn number(o: &Object, k: &str, n: usize) -> Result<(), JsValue> {
        put(o, k, &JsValue::from_f64(n as f64))
    }
    fn emit(on: &Function, kind: &str, o: Object) -> Result<(), JsValue> {
        put(&o, "type", &JsValue::from_str(kind))?;
        on.call1(&JsValue::NULL, &o).map(|_| ())
    }

    fn read_embeds(cfg: &WanConfig, bytes: Vec<u8>) -> Result<Vec<f32>, JsValue> {
        let src = SafetensorsDir::from_bytes(bytes).map_err(err)?;
        let (_, shape, _) = src.raw("prompt_embeds").map_err(err)?;
        let len = match shape.as_slice() {
            [l, d] if *d == cfg.text_dim => *l,
            [1, l, d] if *d == cfg.text_dim => *l,
            _ => return Err(err("prompt_embeds must be [L,text_dim] or [1,L,text_dim]")),
        };
        if len == 0 || len > cfg.text_len { return Err(err("prompt embedding token count is out of range")); }
        let mut v = src.get("prompt_embeds", &shape).map_err(err)?;
        if v.iter().any(|x| !x.is_finite()) { return Err(err("non-finite prompt embeddings")); }
        v.resize(cfg.text_len * cfg.text_dim, 0.0);
        Ok(v)
    }

    async fn run(inner: &Inner, embeds: Vec<u8>, g: Geometry, seed: u64, on: &Function) -> Result<(), JsValue> {
        let (be, cfg) = (&inner.be, &inner.cfg);
        if g.frames > 960 { return Err(err("limit one browser rollout to 960 pixel frames")); }
        g.validate(cfg).map_err(err)?;
        let dit_ref = inner.dit.borrow();
        let dit = dit_ref.as_ref().ok_or_else(|| err("DiT not loaded"))?;
        let tae_ref = inner.tae.borrow();
        let tae = tae_ref.as_ref().ok_or_else(|| err("decoder not loaded"))?;
        let (lt, lh, lw) = g.latent_for(cfg);
        let ccfg = inner.causal.clone();
        let bf = ccfg.block_frames;
        let block = Geometry::with_latent_frames(g.width, g.height, bf, cfg).map_err(err)?;
        let p = plan(cfg, &inner.tcfg, &block, &Device {
            budget_bytes: u64::MAX, max_binding_bytes: be.max_binding(), weight_bytes: 2, act_bytes: 4,
        });
        // Cache and clean-history scratch may be larger than one denoise block.
        let tpf = (lh / cfg.patch) * (lw / cfg.patch);
        let cache = (ccfg.cap_frames as u64) * (tpf as u64) * (cfg.dim() as u64) * 4;
        let largest = p.largest_binding.max(cache);
        if largest > be.max_binding() {
            return Err(err(format!("requested canvas requires at least {} MiB per GPU binding; adapter allows {} MiB", largest >> 20, be.max_binding() >> 20)));
        }
        let e = read_embeds(cfg, embeds)?;
        let prompt = dit.prepare_prompt(be, &e);
        let mut roll = CausalRollout::new(be, dit, ccfg, (lh, lw), p.ffn_chunk.min(8192), seed).map_err(err)?;
        let fence = be.alloc(1);
        be.try_download_async(&fence).await.map_err(err)?;
        emit(on, "prepared", Object::new())?;
        let blocks = lt.div_ceil(bf);
        let mut decoded = tae.state();
        let mut done = 0usize;
        for block_i in 0..blocks {
            if inner.stop.get() { return Err(err("cancelled")); }
            let n = roll.next_block_frames();
            let latent = roll.next_block(be, &prompt).map_err(err)?;
            // The server decoder can consume a whole block, but browser
            // per-binding limits are lower. Keep the state across each latent
            // frame so a block never requires a full-block decoder scratch.
            let plane = lh * lw;
            let one = be.alloc(cfg.in_channels * plane);
            for frame in 0..n {
                if inner.stop.get() { return Err(err("cancelled")); }
                for channel in 0..cfg.in_channels {
                    be.copy(latent, (channel * n + frame) * plane, &one, channel * plane, plane);
                }
                let chunk = tae.launch_chunk_dev(be, &mut decoded, &one, 1, lh, lw);
                let packed = chunk.pack(be);
                let raw = be.try_download_async(&packed).await.map_err(err)?;
                let (count, h, w, mut rgba) = chunk.rgba8(&raw);
                if (w, h) != (g.width, g.height) { return Err(err("decoder canvas mismatch")); }
                let take = count.min(g.frames - done);
                rgba.truncate(take * w * h * 4);
                if take > 0 {
                    let o = Object::new();
                    number(&o, "first", done)?;
                    number(&o, "count", take)?;
                    number(&o, "width", w)?;
                    number(&o, "height", h)?;
                    let bytes: JsValue = Uint8Array::from(&rgba[..]).into();
                    put(&o, "rgba", &bytes)?;
                    emit(on, "frames", o)?;
                    done += take;
                }
                if done == g.frames { break; }
            }
            let o = Object::new();
            number(&o, "index", block_i)?;
            number(&o, "total", blocks)?;
            emit(on, "block", o)?;
            if done == g.frames { return Ok(()); }
        }
        Err(err(format!("decoder emitted {done} frames, wanted {}", g.frames)))
    }
}
