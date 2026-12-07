# 2026-12-07: LongLive Studio on real weights — the streaming engine, the hosted page, and per-shot anchor recall

RunPod EU-RO-1, two pods, one after the other, on the EU weights volume (`fv-weights-h3-ltx-500`):
- round A: `cmd1.log` … `cmd3.log`, `boot.log`;
- round B: `cmd4.log`, `boot2.log`, run after the memory redesign below;
- round C: `cmd5.log`, `boot3.log`, a story whose cut leaves the scene and comes back.

The logs have their URLs stripped. Each pod terminated itself after its last command.

Card: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120), driver 595.112.07, 600 W power limit, 2430 MHz max SM clock. CUDA build of `longlive serve`, bf16 activations, TAEHV decode inside the loop, UMT5 on the CPU (256 cores). Staging onto the container disk:
- `longlive-rs/`: 19.1 GB in 27–33 s;
- the Wan2.2 text encoder and tokenizer: 11.4 GB in 17–56 s.

Each scenario is driven over HTTP by a script, the way the page drives the engine. The script:
- posts the job;
- fetches the JPEG bundles as the page does;
- posts the live controls at set times;
- records when each control was posted and when its first frame could be fetched.

## Engines

| variant | ready after load | peak VRAM |
|---|---|---|
| LongLive 1.0 (Wan2.1-T2V-1.3B + LoRA merged), 832×480, 16 fps | 5.7 s (11 s with the process) | 10.0 GB |
| LongLive 2.0 (Wan2.2-TI2V-5B + LoRA merged), 1280×704, 24 fps | 14.9–19.4 s (18–24 s) | 24.2 GB |

## LongLive 1.0 (`cmd1.log`)

| scenario | what | blocks / frames | wall | first frame | per block | generated |
|---|---|---|---|---|---|---|
| `ll1-live60` | one prompt, two live switches, one extend | 93 / 1113 (69.6 s) | 56.5 s | 4.61 s | 0.480 s denoise + 0.082 s decode | 21.2 fps steady, 16 played |
| `ll1-story` | three shots (switches with recache) | 24 / 285 | 17.0 s | 3.55 s | 0.495 + 0.080 s | 20.3 fps |
| `ll1-stop` | stop at 8 s | 9 of 80 | 8.3 s | 4.00 s | 0.438 + 0.074 s | 21.9 fps |

Switch latency is measured from the POST to the first fetchable frame under the new prompt: 4.43 s and 4.63 s. The first frame is UMT5's encoding (3.1–4.2 s) plus one block.

The engine keeps ahead of playback. However, the switches barely change the picture (`ll1-live60-events.jpg`): the fox keeps trotting through the "looks at the camera" and "heavy snow" prompts. That is LongLive 1.0's recache on these prompts, and `longlive long` does the same.

## LongLive 2.0 (`cmd2.log`, `cmd3.log`)

| scenario | what | blocks / frames | wall | first frame | per block | generated |
|---|---|---|---|---|---|---|
| `ll2-live30` | one prompt, a live cut, a live switch | 23 / 733 (30.5 s) | 57.9 s | 5.85 s | 2.162 s denoise + 0.157 s decode | 13.4 fps steady, 24 played |
| `ll2-story-memory` | kitchen / tram / kitchen, memory on every cut (the first design) | 11 / 349 | 28.3 s | 4.53 s | 2.189 + 0.107 s | 13.1 fps |

LongLive 2.0 at 1280×704 generates at about half its playback rate. The page therefore plays at the model's rate and buffers. The fox → cabin cut takes within a block, though snow from the forest lingers on the cabin floor (`ll2-live30-events.jpg`). The follow-up switch ("a red fox curled up asleep in front of the fire") brings no fox in within the 3 s shown: like LongLive 1.0's switches, a switch inside a scene moves the picture far less than a cut.

Cut latency:
- **Before the fix: 9.65 s.** The engine waited for two UMT5 encodings in turn: the plain prompt, then the prompt with the cut prefix.
- **After the fix** (`cmd3.log`, `ll2-live30-fix`): **7.44 s.** A cut now waits only for its prefixed prompt, which is requested first. The 7.44 s is encode 4.2 s + waiting for the block boundary + one 2.4 s block.
- A plain switch: 6.44 s.

## Anchor memory: from "every cut" to "a cut that returns to shot k"

In the first design, memory was one checkbox per job. Before every cut, the cache was refilled with:
- `G`, the video's first block;
- `M`, chosen by `long`'s rule.

The studio has no entity / location cards, so `M` was always the fallback, the latest block. In `ll2-story-memory` the tram shot ghosted into the kitchen (`ll2-story-memory-events.jpg`, row 2).

The redesign:
- A story shot can name an earlier shot to `recall` (the page: "cut in to: a new scene | shot N").
- Only such a cut refills the cache, with `G` and the recalled shot's first block.
- A plain cut refills nothing.
- Anchors are kept only for the first block and for recalled shots.

Round B (`cmd4.log`) ran the same seeded story twice through the new engine: `ll2-story-plain` with no recall, and `ll2-story-recall` with shot 3 recalling shot 1 (memory event `[0]`). Its timings are the same as round A's: 2.01–2.08 s denoise per block, 13.3–13.9 fps.

`recall-vs-plain.jpg` shows frames 0 / 100 / 140 / 200 / 226 / 260 / 340, with plain on top and recall below.
- **The tram shot ghosts into the kitchen in both runs, with no memory at all in the plain one.** Round A's ghosting was therefore not caused by memory. The kitchen → tram cut does not take on this seed with or without it. This is like round 2's MovieBench office → exterior cuts (`2026-12-06-runpod-pro6000-round2`), while fox → cabin takes.
- The return to the kitchen is clean in both runs, with or without recall. On this story, recall changes the sample but adds nothing visible, because the cache never left the kitchen.

Round C (`cmd5.log`) ran the page's "Forest and back" preset twice with seed 7, once plain and once with shot 3 recalling shot 1 (memory event `[0]`):
- shot 1, 6 s: the fox in the snowy birch forest;
- shot 2, 5 s: a cut to the cabin interior;
- shot 3, 5 s: a cut back to the forest.

`forest-recall-vs-plain.jpg` shows frames 0 / 120 / 170 / 250 / 290 / 330 / 410, plain on top.
- The cabin cut only half takes inside the story: a fireplace and log wall standing in the snow. The same prompt cut to a clean interior in `ll2-live30`, where it came after 9 s of forest instead of 6.5 s.
- Both runs return to the forest, because the prompt alone brings it back.
- **With recall, the fox comes back framed like the opening shot: close and walking toward the camera.** Without recall it is a smaller fox, further away. Recall carries the earlier shot's look, as it should. On one seed, that is the whole evidence.

The redesign stands on cost and clarity, not on this clip:
- The old automatic refill could only bring back the latest block, which is already in the cache.
- It cost a prefill on every cut.
- An explicit recall says what it does.

## The hosted page

https://longlive-rs.pages.dev/studio/ was run from a headless Chromium in the agent sandbox against the engine through the RunPod proxy URL, with `--allow-origin https://longlive-rs.pages.dev`. CORS was accepted and the console showed no errors.
- **LL1 live** (`page-live-b.jpg`): the switch event appeared 5.0 s after the click, and the page showed 18.9–21.5 fps generated.
- **LL2 cut** (`page-cut-b.jpg`): the cabin cut, 1.8 s after the click (its prompt was already in the text cache).
- **LL2 story** (`page-story-c.jpg`): the lighthouse story.

`page-recall-form.png` is the new story form on the synthetic engine in Chromium (CPU backend), with "Back to the kitchen" loaded and shot 3 set to "to shot 1". `cargo test -p longlive-cli --test serve` runs the same recall job over HTTP, and its memory event lists `[0, 1]` for a cut back to shot 2.
