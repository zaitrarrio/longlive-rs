//! FastWan, written once against [`longlive_core::Backend`]: the Wan 2.1 DiT
//! ([`dit`]), the TAEHV decoder ([`taehv`]), the Wan VAE ([`wan_vae`],
//! [`wan_vae_decoder`]), the ×4 upscaler ([`upscale`]), the DMD sampler ([`pipeline`])
//! and the op-level checker every backend must pass ([`check`]).

pub mod causal;
pub mod check;
pub mod clock;
pub mod dit;
pub mod memory;
pub mod memory_chain;
pub mod pipeline;
pub mod resize;
pub mod script;
pub mod taehv;
pub mod upscale;
pub mod wan_vae;
pub mod wan_vae_decoder;

pub use causal::{CausalConfig, CausalRollout};
pub use dit::{Attention, WanDit};
pub use pipeline::{Event, Options, Pipeline, Timings, Video};
pub use taehv::TaeHv;
pub use upscale::Upscaler;
pub use wan_vae::{WanVaeConfig, WanVaeEncoder};
pub use wan_vae_decoder::{VaeFrames, VaeStream, WanVaeDecoder};
