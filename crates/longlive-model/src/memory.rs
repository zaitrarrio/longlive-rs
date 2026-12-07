//! Long-form coherence across shots: an anchor memory in the spirit of
//! Google's co-director stack (CANVAS: "retrieving visual anchors from memory
//! or initializing new ones when needed"; A²RD: per-segment memory that
//! switches between *extrapolation*, advancing the story, and
//! *interpolation*, anchoring to entities and places already shown) on
//! LongLive's own memory mechanism (Agentic LongLive: memory blocks written
//! clean into the attention sink before a shot, [`crate::causal::
//! CausalRollout::prefill`]).
//!
//! The generator itself establishes the anchors: the first block of every
//! shot (the chunk LongLive 2.0 pins as the shot sink) is kept as a clean
//! latent with its text, its shot's entities and location. Before a later
//! shot the memory is `[G, M]`:
//! - `G`, the global anchor: the first block of the video (the global sink);
//! - `M`, the shot anchor: the first block of the shot that best matches the
//!   new one (same location counts 2, each shared entity 1; ties to the most
//!   recent), i.e. interpolation; when the best match is the first shot,
//!   whose first block is `G` already, its last block; when nothing matches,
//!   the previous shot's last block, i.e. extrapolation.
//!
//! Anchors hold latents (5 MB a block for the 5B model at 704p), not K/V
//! (2.6 GB a block): the prefill re-derives K/V with one clean forward per
//! block, as `write_block` does, but at consecutive positions with every
//! earlier block as context. The release's own chain (G at 0, each M one
//! block after the previous on a reference clock, attending to G and the two
//! newest Ms, K/V kept) is [`crate::memory_chain`].

/// One remembered block.
#[derive(Debug, Clone)]
pub struct Anchor {
    pub shot: usize,
    /// `[C, block_frames, h, w]`, clean.
    pub latent: Vec<f32>,
    /// The text the block was generated under.
    pub text: String,
    pub entities: Vec<String>,
    pub location: Option<String>,
}

/// Why a memory block was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recall {
    /// A remembered shot shares the location or entities.
    Interpolate { shot: usize, score: usize },
    /// Nothing matches: continue from the previous shot.
    Extrapolate,
}

#[derive(Debug, Default)]
pub struct AnchorBank {
    /// First block of each shot, in shot order.
    pub anchors: Vec<Anchor>,
    /// The latest block.
    pub last: Option<Anchor>,
    /// The first shot's last block (`M` when the first shot matches).
    pub first_shot_last: Option<Anchor>,
}

fn norm(s: &str) -> String {
    s.trim().to_lowercase()
}

impl AnchorBank {
    /// Keep a shot's first block (its anchor).
    pub fn remember_first(&mut self, a: Anchor) {
        self.anchors.push(a);
    }

    /// Keep the latest block (the extrapolation source).
    pub fn remember_last(&mut self, a: Anchor) {
        if self.anchors.first().is_some_and(|g| g.shot == a.shot) {
            self.first_shot_last = Some(a.clone());
        }
        self.last = Some(a);
    }

    /// The global anchor.
    pub fn global(&self) -> Option<&Anchor> {
        self.anchors.first()
    }

    /// `M` for a shot with these entities / location. `None` when the bank
    /// holds nothing but `G`.
    pub fn recall(&self, entities: &[String], location: Option<&str>) -> (Option<&Anchor>, Recall) {
        let want: Vec<String> = entities.iter().map(|e| norm(e)).collect();
        let loc = location.map(norm);
        let mut best: Option<(usize, &Anchor)> = None;
        for a in &self.anchors {
            let mut score = 0;
            if loc.is_some() && a.location.as_deref().map(norm) == loc {
                score += 2;
            }
            score += a
                .entities
                .iter()
                .filter(|e| want.contains(&norm(e)))
                .count();
            // Ties go to the most recent: later anchors replace equal ones.
            if score > 0 && best.is_none_or(|(s, _)| score >= s) {
                best = Some((score, a));
            }
        }
        match best {
            Some((score, a)) => (
                if self.anchors.first().is_some_and(|g| std::ptr::eq(g, a)) {
                    self.first_shot_last.as_ref()
                } else {
                    Some(a)
                },
                Recall::Interpolate {
                    shot: a.shot,
                    score,
                },
            ),
            None => (self.last.as_ref(), Recall::Extrapolate),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(shot: usize, ents: &[&str], loc: Option<&str>) -> Anchor {
        Anchor {
            shot,
            latent: vec![shot as f32],
            text: format!("shot {shot}"),
            entities: ents.iter().map(|s| s.to_string()).collect(),
            location: loc.map(str::to_string),
        }
    }

    #[test]
    fn interpolates_on_places_and_people_else_extrapolates() {
        let mut b = AnchorBank::default();
        b.remember_first(a(0, &["Anna"], Some("kitchen")));
        b.remember_last(Anchor {
            text: "end of shot 0".into(),
            ..a(0, &["Anna"], Some("kitchen"))
        });
        b.remember_first(a(1, &["Ben"], Some("garden")));
        b.remember_first(a(2, &["Anna", "Ben"], Some("street")));
        b.remember_last(a(2, &[], None));
        // The garden again: shot 1 (location 2 beats one shared person).
        let (m, r) = b.recall(&["anna".into()], Some("Garden"));
        assert_eq!(
            (m.unwrap().shot, r),
            (1, Recall::Interpolate { shot: 1, score: 2 })
        );
        // Ben anywhere: shots 1 and 2 tie; the most recent wins.
        let (m, _) = b.recall(&["Ben".into()], Some("harbour"));
        assert_eq!(m.unwrap().shot, 2);
        // The first shot matches: G is its first block, M its last.
        let (m, r) = b.recall(&[], Some("kitchen"));
        assert_eq!(
            (m.unwrap().text.as_str(), r),
            ("end of shot 0", Recall::Interpolate { shot: 0, score: 2 })
        );
        // Nothing matches: the latest block.
        let (m, r) = b.recall(&["Cleo".into()], None);
        assert_eq!(
            (m.unwrap().text.as_str(), r),
            ("shot 2", Recall::Extrapolate)
        );
    }
}
