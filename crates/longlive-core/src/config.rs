//! Architecture constants. Numbers follow the Diffusers `transformer/config.json`
//! of each checkpoint (and fastvideo-rs `fastvideo-models/src/wan/config.rs`).

/// Wan DiT architecture. Batch is always 1: the DMD-distilled FastWan models
/// run without classifier-free guidance, so a second batch row never exists.
#[derive(Debug, Clone, PartialEq)]
pub struct WanConfig {
    /// Spatial patch (the temporal patch is 1 for every Wan checkpoint).
    pub patch: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub text_dim: usize,
    /// Prompt tokens the text encoder pads to (zeros past the prompt; the DiT
    /// attends to all of them, there is no mask).
    pub text_len: usize,
    pub freq_dim: usize,
    pub ffn_dim: usize,
    pub layers: usize,
    pub eps: f32,
    pub rope_max_seq_len: usize,
    pub rope_theta: f64,
    /// The VAE's spatial compression (8 for Wan 2.1, 16 for Wan 2.2 TI2V-5B).
    pub vae_spatial: usize,
    /// The VAE's temporal compression (4 for every Wan; the first frame is
    /// its own latent frame, so a clip has `4n + 1` frames).
    pub vae_temporal: usize,
    /// Latent channels... are `in_channels`; this is the frame rate the
    /// checkpoint was trained at (16 for Wan 2.1, 24 for Wan 2.2).
    pub fps: usize,
}

impl WanConfig {
    pub fn dim(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Features per token out of `proj_out` (`patch² · out_channels`).
    pub fn patch_features_out(&self) -> usize {
        self.patch * self.patch * self.out_channels
    }

    /// Features per token into the patch embedding (`patch² · in_channels`).
    pub fn patch_features_in(&self) -> usize {
        self.patch * self.patch * self.in_channels
    }

    /// Wan 2.1 T2V 1.3B (`Wan-AI/Wan2.1-T2V-1.3B`, FastWan, Self-Forcing,
    /// LongLive 1.0's `longlive_base.pt` + `lora.pt`).
    pub fn wan21_1_3b() -> Self {
        Self {
            patch: 2,
            heads: 12,
            head_dim: 128,
            in_channels: 16,
            out_channels: 16,
            text_dim: 4096,
            text_len: 512,
            freq_dim: 256,
            ffn_dim: 8960,
            layers: 30,
            eps: 1e-6,
            rope_max_seq_len: 1024,
            rope_theta: 10000.0,
            vae_spatial: 8,
            vae_temporal: 4,
            fps: 16,
        }
    }

    /// Wan 2.1 T2V 14B (`Wan-AI/Wan2.1-T2V-14B`; LongLive-Plug's 14B target):
    /// 40 heads × 128, 40 blocks, FFN 13 824, the 2.1 VAE.
    pub fn wan21_14b() -> Self {
        Self {
            heads: 40,
            ffn_dim: 13824,
            layers: 40,
            ..Self::wan21_1_3b()
        }
    }

    /// Wan 2.2 TI2V 5B (`Wan-AI/Wan2.2-TI2V-5B`; LongLive 2.0, LongLive-Plug's
    /// 5B target, Long-WAM): 24 heads × 128, 30 blocks, FFN 14 336, 48 latent
    /// channels from the 16× / 4× Wan 2.2 VAE, 24 fps. Text-and-image-to-video
    /// through the first latent frame (no image cross-attention).
    pub fn wan22_ti2v_5b() -> Self {
        Self {
            heads: 24,
            ffn_dim: 14336,
            in_channels: 48,
            out_channels: 48,
            vae_spatial: 16,
            fps: 24,
            ..Self::wan21_1_3b()
        }
    }

    /// The pixel size of one token: `vae_spatial · patch`.
    pub fn pixels_per_token(&self) -> usize {
        self.vae_spatial * self.patch
    }

    /// A graph small enough to run on the CPU reference in a unit test. Head
    /// dim stays a multiple of 6 so the 3-axis RoPE split is non-trivial.
    pub fn tiny() -> Self {
        Self {
            patch: 2,
            heads: 2,
            head_dim: 12,
            in_channels: 4,
            out_channels: 4,
            text_dim: 16,
            text_len: 8,
            freq_dim: 16,
            ffn_dim: 40,
            layers: 2,
            eps: 1e-6,
            rope_max_seq_len: 64,
            rope_theta: 10000.0,
            vae_spatial: 8,
            vae_temporal: 4,
            fps: 16,
        }
    }

    /// The tiny graph with Wan 2.2's latent shape (16× VAE, 48 → 6 channels
    /// here): what the LongLive 2.0 rollout checks run on.
    pub fn tiny_wan22() -> Self {
        Self {
            in_channels: 6,
            out_channels: 6,
            vae_spatial: 16,
            fps: 24,
            ..Self::tiny()
        }
    }

    /// [`WanConfig::tiny`] with head_dim 32: the smallest graph the GPU
    /// VSA / flash kernels take (head_dim a multiple of 16).
    pub fn tiny_vsa() -> Self {
        Self {
            head_dim: 32,
            ..Self::tiny()
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "wan21-1.3b"
            | "fastwan21-1.3b"
            | "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"
            | "Wan-AI/Wan2.1-T2V-1.3B" => Some(Self::wan21_1_3b()),
            "wan21-14b" | "Wan-AI/Wan2.1-T2V-14B" => Some(Self::wan21_14b()),
            "wan22-5b" | "wan22-ti2v-5b" | "Wan-AI/Wan2.2-TI2V-5B" => Some(Self::wan22_ti2v_5b()),
            "tiny" => Some(Self::tiny()),
            "tiny-wan22" => Some(Self::tiny_wan22()),
            _ => None,
        }
    }

    /// RoPE split of one head: `(t, h, w)` widths. Diffusers `WanRotaryPosEmbed`:
    /// `h = w = 2·(d/6)`, `t = d − h − w` (44/42/42 for d = 128).
    pub fn rope_split(&self) -> (usize, usize, usize) {
        let hw = 2 * (self.head_dim / 6);
        (self.head_dim - 2 * hw, hw, hw)
    }

    /// Parameter count of the DiT (dense; VSA gates excluded).
    pub fn params(&self) -> usize {
        let d = self.dim();
        let lin = |i: usize, o: usize| i * o + o;
        let block = 4 * lin(d, d) // self q k v o
            + 4 * lin(d, d) // cross q k v o
            + 4 * d // norm_q/norm_k ×2
            + 2 * d // norm2
            + lin(d, self.ffn_dim)
            + lin(self.ffn_dim, d)
            + 6 * d;
        self.layers * block
            + lin(self.patch_features_in(), d)
            + lin(self.freq_dim, d)
            + lin(d, d)
            + lin(d, 6 * d)
            + lin(self.text_dim, d)
            + lin(d, d)
            + lin(d, self.patch_features_out())
            + 2 * d
    }
}

/// TAEHV (madebyollin/taehv) decoder for Wan 2.1 latents: `taew2_1.safetensors`.
#[derive(Debug, Clone, PartialEq)]
pub struct TaeConfig {
    pub latent_channels: usize,
    /// Decoder widths `n_f`.
    pub widths: [usize; 4],
    /// TGrow stride per stage (`decoder_time_upscale = (False, True, True)`).
    pub tgrow: [usize; 3],
    /// MemBlocks per stage.
    pub mem_blocks: usize,
    /// Pixel-shuffle factor after the last conv (1 for taew2_1, 2 for taew2_2).
    pub patch: usize,
    /// Undo the Wan 2.1 VAE latent normalisation (`z·std + mean` per channel)
    /// before the decoder: LightX2V's LightTAE (`lighttaew2_1`) was distilled
    /// on raw VAE latents (its `need_scaled`), TAEHV on normalised ones.
    pub denormalize: bool,
}

/// The Wan 2.1 VAE's per-channel latent statistics (`latents_mean` /
/// `latents_std` of its config; LightX2V's `WanVAE_tiny`).
pub const WAN21_LATENT_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
pub const WAN21_LATENT_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];

/// The Wan 2.2 VAE's per-channel latent statistics (`Wan2.2_VAE.pth`,
/// LongLive 2.0's `WanVAEWrapper`): the DiT works on `(z − mean) / std`.
pub const WAN22_LATENT_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
];
pub const WAN22_LATENT_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

impl TaeConfig {
    pub fn taew2_1() -> Self {
        Self {
            latent_channels: 16,
            widths: [256, 128, 64, 64],
            tgrow: [1, 2, 2],
            mem_blocks: 3,
            patch: 1,
            denormalize: false,
        }
    }

    /// LightX2V's LightTAE for Wan 2.1 (`lightx2v/Autoencoders`,
    /// `lighttaew2_1.safetensors` / `_v2`, Apache-2.0): TAEHV's network and
    /// tensor names, distilled further, decoding raw (denormalised) latents.
    pub fn lighttaew2_1() -> Self {
        Self {
            denormalize: true,
            ..Self::taew2_1()
        }
    }

    /// `taew2_2.safetensors`: Wan 2.2 latents (TI2V-5B / FastWan2.2-5B), 48
    /// channels, 16× spatial — the same network with a ×2 pixel-shuffle head.
    /// It cannot decode Wan 2.1 latents (different latent space).
    pub fn taew2_2() -> Self {
        Self {
            latent_channels: 48,
            patch: 2,
            ..Self::taew2_1()
        }
    }

    pub fn tiny() -> Self {
        Self {
            latent_channels: 4,
            widths: [8, 6, 4, 4],
            tgrow: [1, 2, 2],
            mem_blocks: 3,
            patch: 1,
            denormalize: false,
        }
    }

    /// Output frames per latent frame.
    pub fn t_upscale(&self) -> usize {
        self.tgrow.iter().product()
    }

    /// Priming frames emitted first and trimmed: `4T − 3` frames for Wan.
    pub fn frames_to_trim(&self) -> usize {
        self.t_upscale() - 1
    }

    pub fn spatial_scale(&self) -> usize {
        8 * self.patch
    }

    /// Channels out of the last conv, before the pixel-shuffle.
    pub fn out_channels(&self) -> usize {
        3 * self.patch * self.patch
    }

    pub fn from_file_name(name: &str) -> Option<Self> {
        let n = name.to_ascii_lowercase();
        // LightX2V's files share TAEHV's names after a `light` prefix; their
        // Wan 2.2 LightTAE is not supported (no Wan 2.2 DiT here).
        if n.contains("lighttaew2_1") {
            Some(Self::lighttaew2_1())
        } else if n.contains("lighttae") {
            None
        } else if n.contains("taew2_1") {
            Some(Self::taew2_1())
        } else if n.contains("taew2_2") {
            Some(Self::taew2_2())
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tae_kind_follows_the_file_name() {
        assert_eq!(
            TaeConfig::from_file_name("x/taew2_1.safetensors"),
            Some(TaeConfig::taew2_1())
        );
        let l = TaeConfig::from_file_name("x/lighttaew2_1_v2.safetensors").unwrap();
        assert!(l.denormalize && l.latent_channels == 16);
        assert_eq!(TaeConfig::from_file_name("lighttaew2_2.safetensors"), None);
    }

    #[test]
    fn wan_presets_have_their_parameter_counts() {
        let p = WanConfig::wan21_1_3b().params();
        // Wan2.1-T2V-1.3B reports 1.42 B parameters for the DiT.
        assert!((1_400_000_000..1_440_000_000).contains(&p), "{p}");
        let p = WanConfig::wan22_ti2v_5b().params();
        assert!((4_900_000_000..5_100_000_000).contains(&p), "{p}");
        let p = WanConfig::wan21_14b().params();
        assert!((14_000_000_000..14_400_000_000).contains(&p), "{p}");
    }

    #[test]
    fn wan22_token_grid() {
        // LongLive 2.0: 1280×704 → 80×44 latent → 40×22 = 880 tokens per frame.
        let c = WanConfig::wan22_ti2v_5b();
        assert_eq!(c.pixels_per_token(), 32);
        assert_eq!(
            (704 / c.pixels_per_token()) * (1280 / c.pixels_per_token()),
            880
        );
    }

    #[test]
    fn rope_split_matches_diffusers() {
        assert_eq!(WanConfig::wan21_1_3b().rope_split(), (44, 42, 42));
        assert_eq!(WanConfig::tiny().rope_split(), (4, 4, 4));
    }

    #[test]
    fn taehv_frames() {
        let t = TaeConfig::taew2_1();
        assert_eq!(t.t_upscale(), 4);
        assert_eq!(21 * t.t_upscale() - t.frames_to_trim(), 81);
    }
}
