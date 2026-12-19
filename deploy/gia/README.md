# LongLive 2.0 on RunPod

Use this directory from the root of zaitrarrio/longlive-rs. The checked upstream revision was 1a4433af3f839624c9d4916b0ec4336599324f83. This build replaces only the generic queue job handler inside the build tree. It reuses the native worker polling and heartbeat code. The rest of the repository keeps its existing behavior.

## Build and connect

```sh
docker build --platform linux/amd64 -f deploy/gia/Dockerfile -t gia-longlive .
docker run --rm --gpus all gia-longlive check --backend wgpu
```

Create a **queue** endpoint. Leave the image entrypoint and command intact. Keep the RunPod API key and the internal service token out of browser code. Use the Gia-authenticated gateway to submit jobs.

- Recommended starting settings are one concurrent job, zero minimum workers, maximum one worker, five seconds idle timeout, 1,800 seconds execution timeout, at least 24 GiB of writable disk, and an NVIDIA GPU with 48 GiB or more of VRAM. These settings need a real hardware test. Allow extra VRAM at the largest resolution.
- The host must mount a functional NVIDIA Vulkan ICD with the graphics capability. Verify the reported adapter on that host. The deployed renderer refuses software adapters.
- Provide both checkpoint files in the read-only directory at `/runpod-volume/longlive-rs` or set the secret environment binding `LONGLIVE_WEIGHTS_TOKEN` to let each worker fetch the pinned originals. Override the mount path with `LONGLIVE_MODEL_DIR`.
- The fixed download base is `https://encoders.gialabs.sh/internal/weights/`. The request sends a bearer credential, accepts no redirects, and requires each 206 response to include the correct Content-Range and Content-Length. The two objects total 10,022,508,240 bytes. Reads use 64 MiB ranges with up to four repeated ranges per file. The download deadline is 800 seconds. SHA256 verification runs before publishing a file into the worker-local cache. Processes that restart verify the cache again.
- The R2 source is `fv-weights/weights/longlive-rs/564d3ef-20261206/`. The files are `longlive2-5b.safetensors` and `taew2_2.safetensors`. The digests in weights.rs come from the upstream fetch-convert.log. Model files stay outside the image. A cold worker without a local mount needs the entire download. A warm worker can reuse files. GPU model state is reloaded for each request.

## Gateway contract

For a single continuous shot, encode the prompt with Wan UMT5-XXL. Pass standard base64 of the entire EMB1 v1 BF16 wire response to the private queue. Up to 512 real rows of 4,096 elements each are supported. The renderer pads the context in gallery::load_embeds. This implementation accepts neither raw command-line arguments nor URLs, files, model paths or upload destinations from users.

```json
{"input":{"emb1_b64":"<base64-encoded-EMB1>","width":640,"height":352,"frames":120,"seed":1}}
```

All numeric arguments are optional, with the defaults shown. Dimensions must be one of 640×352, 960×544 or 1280×704. The seed must be an unsigned 32-bit integer. Requests take 1–125 frames at 24 fps. The renderer produces whole blocks of 29, 61, 93 or 125 frames. The video-only FFmpeg build trims the last block, converts full-range BT.601 YUV444 into limited-range BT.709 YUV420 and packages H.264 in MP4. The private queue returns `output.video_b64`, `mime`, `width`, `height`, `frames`, `fps` and `seed`. The encoded file cap is 4,500,000 bytes before base64. Use independent requests for different shots. Multi-shot changes and control images are outside this interface.

## Reproduce

The Docker build runs the adapter tests with its reduced FFmpeg executable and checks both programs in the collected runtime. For a local source test, run the following from a **disposable copy** of the repository. The installer rewrites the source and lockfile in that copy.

```sh
sh deploy/gia/install-worker.sh
GIA_TEST_FFMPEG="$(command -v ffmpeg)" cargo test --locked -p longlive-cli --bin longlive
cargo build --locked -p longlive-cli --bin longlive
target/debug/longlive long --synthetic --variant longlive2 --backend cpu --prompt "A boat under a lighthouse" --frames 29 --out cpu.y4m
target/debug/longlive long --synthetic --variant longlive2 --backend wgpu --prompt "A boat under a lighthouse" --frames 29 --out gpu.y4m
```

In a local source checkout with the locked weights-rs commit supplied via an equivalent path, 18 CLI tests passed including five new adapter tests. A 29-frame synthetic CPU rollout and the same wgpu rollout on software Vulkan SwiftShader each decoded 48×32 frames at 24 fps. Maximum absolute difference was one 8-bit level. A stripped FFmpeg 7.1.6 test build produced 29 H.264 frames in an MP4. The software-adapter override was used only for this test. Physical GPU performance, live R2 download and checkpoint-backed rendering require deployment verification.
