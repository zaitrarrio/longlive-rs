//! Story inputs for `longlive long`: a structured story (JSON) and MovieBench
//! movies, both turned into a [`Script`].
//!
//! Story JSON (`--story`):
//!
//! ```json
//! {
//!   "style": "cinematic, 35 mm film, soft daylight",
//!   "negative": "blurry, distorted",
//!   "characters": {"Anna": "a woman in her thirties, short red hair, green coat"},
//!   "locations": {"kitchen": "a small sunlit kitchen with blue tiles"},
//!   "shots": [
//!     {"prompt": "Anna pours coffee and looks out of the window.",
//!      "characters": ["Anna"], "location": "kitchen",
//!      "camera": "slow push-in", "seconds": 4, "cut": true}
//!   ]
//! }
//! ```
//!
//! Each shot's text is its action followed by the cards of the characters and
//! the place it names, verbatim, then the camera and the style: CANVAS's
//! structured entity state as text, so every shot that shows Anna describes
//! her with the same words. `seconds` (or `blocks`) sets the length; `cut`
//! defaults to true.
//!
//! MovieBench (`--moviebench <movie dir>`, showlab/MovieBench
//! `Annotation_Shot_Desc_*/<movie>/`): one JSON per shot named
//! `<movie>_HH.MM.SS.mmm-HH.MM.SS.mmm.json` with `Characters` (name →
//! appearance and behaviour), `Style Elements`, `Plot`, `Background
//! Description` and `Camera Motion`. Shots are ordered by start time and keep
//! their duration; a character's card is the description of their first shot
//! (a fixed identity), the shot's own description of them is not repeated.

use anyhow::{Context, Result, bail};
use longlive_model::script::{Script, Shot};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Deserialize)]
struct StoryFile {
    #[serde(default)]
    style: Option<String>,
    #[serde(default)]
    negative: Option<String>,
    #[serde(default)]
    characters: BTreeMap<String, String>,
    #[serde(default)]
    locations: BTreeMap<String, String>,
    shots: Vec<StoryShot>,
}

#[derive(Deserialize)]
struct StoryShot {
    prompt: String,
    #[serde(default)]
    characters: Vec<String>,
    #[serde(default)]
    location: Option<String>,
    #[serde(default)]
    camera: Option<String>,
    #[serde(default)]
    seconds: Option<f64>,
    #[serde(default)]
    blocks: Option<usize>,
    #[serde(default)]
    cut: Option<bool>,
}

/// Blocks for `seconds` of video: a block is `4 · block_frames` frames.
pub fn blocks_for(seconds: f64, fps: usize, block_frames: usize) -> usize {
    ((seconds * fps as f64 / (4 * block_frames) as f64).round() as usize).max(1)
}

fn sentence(s: &str) -> String {
    let t = s.trim();
    if t.is_empty() || t.ends_with(['.', '!', '?']) {
        t.to_string()
    } else {
        format!("{t}.")
    }
}

/// Compose a shot's text from its action and its entities' cards.
fn compose(
    action: &str,
    chars: &[(String, String)],
    place: Option<&str>,
    camera: Option<&str>,
    style: Option<&str>,
) -> String {
    let mut parts = vec![sentence(action)];
    for (name, card) in chars {
        parts.push(sentence(&format!("{name}: {card}")));
    }
    if let Some(p) = place {
        parts.push(sentence(&format!("Setting: {p}")));
    }
    if let Some(c) = camera.filter(|c| !c.trim().is_empty()) {
        parts.push(sentence(&format!("Camera: {c}")));
    }
    if let Some(s) = style.filter(|s| !s.trim().is_empty()) {
        parts.push(sentence(&format!("Style: {s}")));
    }
    parts.retain(|p| !p.is_empty());
    parts.join(" ")
}

pub fn parse_story(text: &str, fps: usize, block_frames: usize) -> Result<Script> {
    let f: StoryFile = serde_json::from_str(text).context("story JSON")?;
    if f.shots.is_empty() {
        bail!("the story has no shots");
    }
    let mut shots = Vec::new();
    for (i, s) in f.shots.iter().enumerate() {
        let mut chars = Vec::new();
        for c in &s.characters {
            let card = f.characters.get(c).with_context(|| {
                format!("shot {i}: character {c:?} has no card in \"characters\"")
            })?;
            chars.push((c.clone(), card.clone()));
        }
        let place = match &s.location {
            Some(l) => Some(
                f.locations
                    .get(l)
                    .with_context(|| {
                        format!("shot {i}: location {l:?} has no card in \"locations\"")
                    })?
                    .as_str(),
            ),
            None => None,
        };
        let blocks = match (s.blocks, s.seconds) {
            (Some(b), _) if b > 0 => Some(b),
            (Some(_), _) => bail!("shot {i}: blocks must be positive"),
            (None, Some(sec)) if sec > 0.0 => Some(blocks_for(sec, fps, block_frames)),
            (None, Some(_)) => bail!("shot {i}: seconds must be positive"),
            (None, None) => None,
        };
        shots.push(Shot {
            prompt: compose(
                &s.prompt,
                &chars,
                place,
                s.camera.as_deref(),
                f.style.as_deref(),
            ),
            blocks,
            cut: s.cut.unwrap_or(true),
            entities: s.characters.clone(),
            location: s.location.clone(),
        });
    }
    Ok(Script {
        shots,
        negative: f.negative,
    })
}

#[derive(Deserialize)]
struct MovieBenchShot {
    #[serde(rename = "Characters", default)]
    characters: BTreeMap<String, String>,
    #[serde(rename = "Style Elements", default)]
    style: Vec<String>,
    #[serde(rename = "Plot", default)]
    plot: String,
    #[serde(rename = "Background Description", default)]
    background: String,
    #[serde(rename = "Camera Motion", default)]
    camera: String,
}

/// `HH.MM.SS.mmm` → seconds.
fn stamp(s: &str) -> Option<f64> {
    let p: Vec<&str> = s.split('.').collect();
    if p.len() != 4 {
        return None;
    }
    let h: f64 = p[0].parse().ok()?;
    let m: f64 = p[1].parse().ok()?;
    let sec: f64 = p[2].parse().ok()?;
    let ms: f64 = p[3].parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + sec + ms / 1000.0)
}

/// `(start, end)` from `<movie>_HH.MM.SS.mmm-HH.MM.SS.mmm.json`.
pub fn shot_times(file_stem: &str) -> Option<(f64, f64)> {
    let tail = file_stem.rsplit('_').next()?;
    let (a, b) = tail.split_once('-')?;
    Some((stamp(a)?, stamp(b)?))
}

/// A MovieBench movie folder as a script: shots `first .. first + max`.
pub fn parse_moviebench(
    dir: &Path,
    fps: usize,
    block_frames: usize,
    first: usize,
    max: Option<usize>,
) -> Result<Script> {
    let mut files = Vec::new();
    for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let p = e?.path();
        if p.extension().is_some_and(|x| x == "json")
            && let Some((a, b)) = p.file_stem().and_then(|s| s.to_str()).and_then(shot_times)
        {
            files.push((a, b, p));
        }
    }
    if files.is_empty() {
        bail!(
            "{}: no MovieBench shot files (<movie>_HH.MM.SS.mmm-HH.MM.SS.mmm.json)",
            dir.display()
        );
    }
    files.sort_by(|x, y| x.0.total_cmp(&y.0));
    let take = max.unwrap_or(usize::MAX);
    let mut cards: BTreeMap<String, String> = BTreeMap::new();
    let mut shots = Vec::new();
    for (a, b, p) in files.into_iter().skip(first).take(take) {
        let s: MovieBenchShot = serde_json::from_str(
            &std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?,
        )
        .with_context(|| format!("{}: not a MovieBench shot", p.display()))?;
        let mut chars = Vec::new();
        for (name, desc) in &s.characters {
            let card = cards.entry(name.clone()).or_insert_with(|| desc.clone());
            chars.push((name.clone(), card.clone()));
        }
        let style = s.style.join(", ");
        shots.push(Shot {
            prompt: compose(
                &s.plot,
                &chars,
                (!s.background.trim().is_empty()).then_some(s.background.as_str()),
                Some(&s.camera),
                Some(&style),
            ),
            blocks: Some(blocks_for((b - a).max(0.0), fps, block_frames)),
            cut: true,
            entities: s.characters.keys().cloned().collect(),
            location: None,
        });
    }
    if shots.is_empty() {
        bail!("{}: no shots from {first}", dir.display());
    }
    Ok(Script {
        shots,
        negative: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn story_cards_are_verbatim_in_every_shot() {
        let s = parse_story(
            r#"{"style": "35 mm film",
                "characters": {"Anna": "short red hair, green coat"},
                "locations": {"kitchen": "a sunlit kitchen with blue tiles"},
                "shots": [
                  {"prompt": "Anna pours coffee", "characters": ["Anna"], "location": "kitchen", "seconds": 4},
                  {"prompt": "A tram passes in the rain", "camera": "static", "blocks": 2, "cut": false},
                  {"prompt": "Anna sits down", "characters": ["Anna"], "location": "kitchen"}
                ]}"#,
            24,
            8,
        )
        .unwrap();
        assert_eq!(
            s.shots[0].prompt,
            "Anna pours coffee. Anna: short red hair, green coat. Setting: a sunlit kitchen with blue tiles. Style: 35 mm film."
        );
        // 4 s at 24 fps = 96 frames = 3 blocks of 32.
        assert_eq!(s.shots[0].blocks, Some(3));
        assert_eq!(s.shots[1].blocks, Some(2));
        assert!(!s.shots[1].cut && s.shots[2].cut);
        assert_eq!(s.shots[2].entities, vec!["Anna".to_string()]);
        assert_eq!(s.shots[2].location.as_deref(), Some("kitchen"));
        assert!(
            parse_story(
                r#"{"shots": [{"prompt": "x", "characters": ["Bo"]}]}"#,
                24,
                8
            )
            .is_err()
        );
    }

    #[test]
    fn moviebench_shots_in_time_order_with_fixed_cards() {
        let dir = std::env::temp_dir().join(format!("longlive-mb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let shot = |name: &str, desc: &str, plot: &str| {
            format!(
                r#"{{"Characters": {{"{name}": "{desc}"}}, "Style Elements": ["warm", "handheld"],
                    "Plot": "{plot}", "Background Description": "a diner", "Camera Motion": "pan left"}}"#
            )
        };
        std::fs::write(
            dir.join("0002_Movie_00.00.10.000-00.00.12.000.json"),
            shot("Carol", "waitress, smiling now", "Carol brings coffee"),
        )
        .unwrap();
        std::fs::write(
            dir.join("0002_Movie_00.00.01.000-00.00.04.000.json"),
            shot("Carol", "waitress in a blue uniform", "Carol wipes a table"),
        )
        .unwrap();
        let s = parse_moviebench(&dir, 16, 3, 0, None).unwrap();
        assert_eq!(s.shots.len(), 2);
        assert!(s.shots[0].prompt.starts_with("Carol wipes a table."));
        // The card stays the first shot's description.
        assert!(
            s.shots[1]
                .prompt
                .contains("Carol: waitress in a blue uniform.")
        );
        assert!(
            s.shots[1]
                .prompt
                .ends_with("Camera: pan left. Style: warm, handheld.")
        );
        // 3 s at 16 fps = 48 frames = 4 blocks of 12; 2 s = 32 frames ≈ 3.
        assert_eq!(s.shots[0].blocks, Some(4));
        assert_eq!(s.shots[1].blocks, Some(3));
        assert_eq!(
            shot_times("x_y_01.02.03.500-01.02.04.000"),
            Some((3723.5, 3724.0))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
