//! A video as a list of shots, planned onto rollout blocks.
//!
//! LongLive 1.0's interactive mode switches prompts at given latent frames
//! (`switch_frame_indices`) and recaches; LongLive 2.0 gives every block a
//! prompt and marks a new shot with a text prefix (`utils/dataset.py`,
//! `DEFAULT_SCENE_CUT_PREFIX`), which advances the shot RoPE offset and pins
//! the shot sink. A [`Script`] says both: shots in order, each with an
//! optional length in blocks and whether it starts with a cut, and
//! [`Script::plan`] turns it into one [`BlockPlan`] per block with
//! `MultiTextConcatDataset._apply_shot_durations`'s rule: shots without a
//! length share the blocks left evenly (the first ones take the remainder),
//! a script longer than the video is truncated, a shorter one extends its
//! last shot.

/// LongLive 2.0's scene-cut prefix (`DEFAULT_SCENE_CUT_PREFIX`): prepended
/// to the first block's prompt of every shot after the first. The model was
/// trained to read it as a cut.
pub const SCENE_CUT_PREFIX: &str = "The scene transitions. ";

#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub prompt: String,
    /// Length in blocks; `None` shares what the other shots leave.
    pub blocks: Option<usize>,
    /// The shot starts with a scene cut (LongLive 2.0: prefix, pinned sink,
    /// RoPE offset). Without one a new shot is a prompt switch: LongLive 1.0
    /// recaches the window under the new prompt, LongLive 2.0 just conditions
    /// the next blocks on it. Ignored for the first shot.
    pub cut: bool,
    /// Characters / objects the shot shows (story scripts, MovieBench's
    /// `Characters`): what the anchor memory matches shots on.
    pub entities: Vec<String>,
    /// The place the shot is set in, if named.
    pub location: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Script {
    pub shots: Vec<Shot>,
    /// The CFG negative prompt (used only with guidance ≠ 1).
    pub negative: Option<String>,
}

/// What one block runs under.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockPlan {
    /// The text to encode for this block (with the cut prefix where due).
    pub text: String,
    /// The shot index.
    pub shot: usize,
    /// The block starts a shot that begins with a scene cut.
    pub cut: bool,
    /// The block starts a new shot (cut or switch); false for block 0.
    pub new_shot: bool,
}

impl Script {
    /// One prompt for the whole video.
    pub fn single(prompt: &str) -> Self {
        Self {
            shots: vec![Shot {
                prompt: prompt.to_string(),
                blocks: None,
                cut: false,
                entities: Vec::new(),
                location: None,
            }],
            negative: None,
        }
    }

    /// One shot per non-empty line (`#` lines skipped), each after the first
    /// a cut: LongLive 2.0's multi-line prompt files. A line `N | prompt`
    /// gives the shot `N` blocks; a line starting `~` is a switch, not a cut.
    pub fn parse_text(text: &str) -> Result<Self, String> {
        let mut shots = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let (cut, l) = match l.strip_prefix('~') {
                Some(rest) => (false, rest.trim_start()),
                None => (true, l),
            };
            let (blocks, prompt) = match l.split_once('|') {
                Some((n, p)) if n.trim().chars().all(|c| c.is_ascii_digit()) => {
                    let n: usize = n
                        .trim()
                        .parse()
                        .map_err(|_| format!("line {}: bad block count", i + 1))?;
                    if n == 0 {
                        return Err(format!("line {}: a shot needs at least one block", i + 1));
                    }
                    (Some(n), p.trim())
                }
                _ => (None, l),
            };
            if prompt.is_empty() {
                return Err(format!("line {}: empty prompt", i + 1));
            }
            shots.push(Shot {
                prompt: prompt.to_string(),
                blocks,
                cut,
                entities: Vec::new(),
                location: None,
            });
        }
        if shots.is_empty() {
            return Err("the script has no prompts".into());
        }
        Ok(Self {
            shots,
            negative: None,
        })
    }

    /// Per-shot lengths over `blocks` blocks.
    pub fn durations(&self, blocks: usize) -> Vec<usize> {
        let fixed: usize = self.shots.iter().filter_map(|s| s.blocks).sum();
        let free = self.shots.iter().filter(|s| s.blocks.is_none()).count();
        let rest = blocks.saturating_sub(fixed);
        let (base, extra) = if free > 0 {
            (rest / free, rest % free)
        } else {
            (0, 0)
        };
        let mut k = 0;
        let want: Vec<usize> = self
            .shots
            .iter()
            .map(|s| {
                s.blocks.unwrap_or_else(|| {
                    k += 1;
                    base + usize::from(k <= extra)
                })
            })
            .collect();
        // _apply_shot_durations: clamp to the video, extend the last shot.
        let mut out = Vec::new();
        let mut left = blocks;
        for d in want {
            if left == 0 {
                break;
            }
            let take = d.min(left);
            out.push(take);
            left -= take;
        }
        if left > 0
            && let Some(last) = out.last_mut()
        {
            *last += left;
        }
        out
    }

    /// One plan per block. `cut_prefix` is the text a cut prepends
    /// ([`SCENE_CUT_PREFIX`] for LongLive 2.0, `None` for 1.0).
    pub fn plan(&self, blocks: usize, cut_prefix: Option<&str>) -> Vec<BlockPlan> {
        let mut plan = Vec::with_capacity(blocks);
        for (si, d) in self.durations(blocks).into_iter().enumerate() {
            let shot = &self.shots[si];
            for b in 0..d {
                let first = b == 0 && si > 0;
                let cut = first && shot.cut;
                let text = match (cut, cut_prefix) {
                    (true, Some(p)) => format!("{p}{}", shot.prompt),
                    _ => shot.prompt.clone(),
                };
                plan.push(BlockPlan {
                    text,
                    shot: si,
                    cut,
                    new_shot: first,
                });
            }
        }
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_spread_matches_the_release() {
        // _even_durations: divmod(total, shots), the first shots take one more.
        let s = Script::parse_text("a\nb\nc\n").unwrap();
        assert_eq!(s.durations(16), vec![6, 5, 5]);
        let p = s.plan(16, Some(SCENE_CUT_PREFIX));
        assert_eq!(p.len(), 16);
        assert_eq!(p[0].text, "a");
        assert!(!p[0].cut && !p[0].new_shot);
        assert_eq!(p[6].text, "The scene transitions. b");
        assert!(p[6].cut && p[6].new_shot);
        assert_eq!(p[7].text, "b");
        assert_eq!(p[11].text, "The scene transitions. c");
    }

    #[test]
    fn fixed_lengths_switches_and_clamping() {
        let s = Script::parse_text("2 | a\n~ b\n3|c").unwrap();
        assert_eq!(s.shots[1].cut, false);
        assert_eq!(s.durations(10), vec![2, 5, 3]);
        let p = s.plan(10, None);
        assert!(p[2].new_shot && !p[2].cut);
        assert_eq!(p[2].text, "b");
        // Longer than the video: truncated; shorter: the last shot extends.
        // The free shot gets nothing once the fixed ones fill the video.
        assert_eq!(s.durations(4), vec![2, 0, 2]);
        assert_eq!(s.durations(3), vec![2, 0, 1]);
        let t = Script::parse_text("2|a\n2|b").unwrap();
        assert_eq!(t.durations(7), vec![2, 5]);
    }

    #[test]
    fn bad_scripts_are_errors() {
        assert!(Script::parse_text("# only a comment\n").is_err());
        assert!(Script::parse_text("0 | a").is_err());
        assert!(Script::parse_text("3 |  ").is_err());
    }
}
