//! Pixel ↔ latent ↔ token shapes for a Wan clip. The VAE factors come from
//! the [`WanConfig`] (8× / 4× for Wan 2.1, 16× / 4× for Wan 2.2 TI2V-5B);
//! the `cfg`-less methods assume Wan 2.1's.

use crate::{Error, Result, config::WanConfig};

/// Wan 2.1 VAE: 8× spatial, 4× temporal with a causal first frame.
pub const VAE_SPATIAL: usize = 8;
pub const VAE_TEMPORAL: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub width: usize,
    pub height: usize,
    /// Pixel frames, `4n + 1`.
    pub frames: usize,
}

impl Geometry {
    /// Wan 2.1 1.3B's served default: 832×480, 81 frames (5 s at 16 fps).
    pub const WAN21_480P: Self = Self {
        width: 832,
        height: 480,
        frames: 81,
    };

    /// LongLive 1.0's clip: 832×480, 120 latent frames = 477 pixel frames
    /// (`num_output_frames: 120`, ~30 s at 16 fps).
    pub const LONGLIVE1_480P: Self = Self {
        width: 832,
        height: 480,
        frames: 477,
    };

    /// LongLive 2.0's canvas: 1280×704 at 24 fps; 128 latent frames = 509
    /// pixel frames (~21 s).
    pub const LONGLIVE2_704P: Self = Self {
        width: 1280,
        height: 704,
        frames: 509,
    };

    pub fn new(width: usize, height: usize, frames: usize) -> Result<Self> {
        let g = Self {
            width,
            height,
            frames,
        };
        g.validate(&WanConfig::wan21_1_3b())?;
        Ok(g)
    }

    /// A geometry for `latent_frames` latent frames (`vae_temporal·(n − 1) + 1`
    /// pixel frames).
    pub fn with_latent_frames(
        width: usize,
        height: usize,
        latent_frames: usize,
        cfg: &WanConfig,
    ) -> Result<Self> {
        if latent_frames == 0 {
            return Err(Error::Geometry("0 latent frames".into()));
        }
        let g = Self {
            width,
            height,
            frames: cfg.vae_temporal * (latent_frames - 1) + 1,
        };
        g.validate(cfg)?;
        Ok(g)
    }

    pub fn validate(&self, cfg: &WanConfig) -> Result<()> {
        let cell = cfg.pixels_per_token();
        if self.width == 0 || self.height == 0 || self.width % cell != 0 || self.height % cell != 0
        {
            return Err(Error::Geometry(format!(
                "{}x{} is not a positive multiple of {cell}",
                self.width, self.height
            )));
        }
        if self.frames == 0 || (self.frames - 1) % cfg.vae_temporal != 0 {
            return Err(Error::Geometry(format!(
                "{} frames is not {}n+1",
                self.frames, cfg.vae_temporal
            )));
        }
        Ok(())
    }

    /// Latent `(T, H, W)` for Wan 2.1's VAE (8× / 4×).
    pub fn latent(&self) -> (usize, usize, usize) {
        (
            (self.frames - 1) / VAE_TEMPORAL + 1,
            self.height / VAE_SPATIAL,
            self.width / VAE_SPATIAL,
        )
    }

    /// Latent `(T, H, W)` for the config's VAE.
    pub fn latent_for(&self, cfg: &WanConfig) -> (usize, usize, usize) {
        (
            (self.frames - 1) / cfg.vae_temporal + 1,
            self.height / cfg.vae_spatial,
            self.width / cfg.vae_spatial,
        )
    }

    /// Token grid `(T, H/p, W/p)`.
    pub fn grid(&self, cfg: &WanConfig) -> (usize, usize, usize) {
        let (t, h, w) = self.latent_for(cfg);
        (t, h / cfg.patch, w / cfg.patch)
    }

    pub fn tokens(&self, cfg: &WanConfig) -> usize {
        let (t, h, w) = self.grid(cfg);
        t * h * w
    }

    pub fn latent_len(&self, cfg: &WanConfig) -> usize {
        let (t, h, w) = self.latent_for(cfg);
        cfg.in_channels * t * h * w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wan21_480p_shapes() {
        let g = Geometry::WAN21_480P;
        let cfg = WanConfig::wan21_1_3b();
        assert_eq!(g.latent(), (21, 60, 104));
        assert_eq!(g.grid(&cfg), (21, 30, 52));
        assert_eq!(g.tokens(&cfg), 32760);
        // LongLive 1.0: 120 latent frames of 1560 tokens.
        let g = Geometry::LONGLIVE1_480P;
        assert_eq!(g.latent().0, 120);
        assert_eq!(g.tokens(&cfg) / 120, 1560);
    }

    #[test]
    fn wan22_704p_shapes() {
        let cfg = WanConfig::wan22_ti2v_5b();
        let g = Geometry::LONGLIVE2_704P;
        g.validate(&cfg).unwrap();
        assert_eq!(g.latent_for(&cfg), (128, 44, 80));
        assert_eq!(g.grid(&cfg), (128, 22, 40));
        assert_eq!(g.tokens(&cfg), 128 * 880);
        assert_eq!(g.latent_len(&cfg), 48 * 128 * 44 * 80);
        assert_eq!(
            Geometry::with_latent_frames(1280, 704, 128, &cfg).unwrap(),
            g
        );
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(Geometry::new(830, 480, 81).is_err());
        assert!(Geometry::new(832, 480, 80).is_err());
        assert!(Geometry::new(832, 480, 1).is_ok());
    }
}
