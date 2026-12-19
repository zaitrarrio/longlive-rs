# Browser-only LongLive runtime (ABI 1)

This branch adds a dedicated wasm-bindgen API over the same causal rollout and
TAEHV implementation used by the native LongLive CLI. It is not the native
HTTP studio and does not contact a video-rendering server. It can use an
external text encoder, which must be compatible with the exact training
checkpoint. This is a candidate runtime: compilation, GPU memory feasibility,
quality, and output parity must be verified before publication.

## Build the artifact

From the repository root (current stable Rust, WebAssembly target):

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.127 --locked
bash scripts/build-browser.sh
```

Also available as a manually triggered GitHub Actions workflow. The output
contains `web/pkg/longlive_web.js` and `longlive_web_bg.wasm`. Publish both
under Gia Cinema's `/web/vendor/longlive/` alongside a manifest; serve WASM
as `application/wasm`. No inference hardware is used by the build.

## Export the correct model

Use the released base transformer and matching LongLive LoRA (not FastWan
DMD weights or an arbitrary Self-Forcing checkpoint). On an appropriately
sized native machine:

```sh
cargo run --release -p longlive-cli -- quantize \
  --variant longlive --transformer /path/to/wan21/transformer \
  --lora /path/to/longlive/adapter.safetensors \
  --weights int4-hqq-g64 --out longlive1-int4.safetensors
```

For LongLive 2.0 use `--variant longlive2`, its Wan2.2-TI2V-5B transformer and
released adapter. This path merges the released adapter before quantization,
then writes block-ordered safetensors (head then blocks). Use the Wan-version
matching TAEHV decoder. Export has substantial host memory requirements;
it is an offline packaging task, not a request-time browser operation.
Quantization fidelity and release-specific licenses must be checked.

Publish the exact checkpoint and decoder at a versioned, trusted HTTPS
artifact origin; range GETs must return HTTP 206 and CORS must permit Gia
Cinema's origin. In Gia Cinema, explicitly authorize that origin in CSP.
The browser streams block ranges into the model rather than fetching a single
multi-gigabyte WASM allocation. Do not publish weights you are not permitted
to redistribute.

## Runtime manifest

The deployment manifest is deliberately not shipped as an active configuration.
Populate it only after the checkpoint, matching decoder and JS/WASM are
actually available. `build` is the source commit SHA; `revision` is the
immutable checkpoint artifact revision (hex, 12-64 chars). Example of the
required shape (all values are placeholders):

```json
{
  "abi": 1,
  "build": "<source-sha>",
  "models": {
    "longlive": {
      "runtimeVariant": "longlive",
      "fps": 16,
      "width": 480,
      "height": 272,
      "weightVariant": "f4",
      "baseURL": "<trusted-https-versioned-artifact-origin>",
      "weights": {
        "variants": {"f4": {"file": "longlive1-int4.safetensors", "bytes": "<integer, exact content length>"}},
        "tae": {"file": "tae.safetensors", "bytes": "<integer, exact content length>"}
      },
      "revision": "<checkpoint-sha>",
      "encoder": "umt5-xxl/wan@v1",
      "license": "<checkpoint-license>"
    }
  }
}
```

The encoder ID is an operator attestation, not a shape-only compatibility
check: compare tokenizer, weighting, normalization and embeddings against the
native checkpoint before enabling it. Gia Cinema obtains compatible BF16
embeddings through its authenticated FastWan embeddings route. If equivalence
is not established, leave the model unconfigured.

Supported profile names are `longlive`, `longlive-infinity` (16fps, 480×272
or 832×480) and `longlive2` (24fps, 1280×704). A device may reject a profile
when per-binding allocation or GPU memory is insufficient. The small
`tiny-longlive` Rust variant is for native shape/synthetic smoke testing, not
a production profile.

## JavaScript API

- `createEngine(variant)` creates an engine backed by local WebGPU.
- `runtimeAbi()`, `layers()`, `adapter()`, `limits()`, `maxBinding()` report
  runtime capabilities.
- `addBlock(safetensorsBytes)` ingests blocks in order, `finishDit(headBytes)`
  finalizes weight loading, and `loadTae(decoderBytes)` loads the decoder.
- `generateLong(embedsBytes,width,height,frames,seed,onEvent)` returns a
  promise. The frames argument obeys geometry's 4n+1 grid. The sink/window
  cache and decoder state are preserved across all generated blocks. Event
  types: prepared, frames (first,count,width,height,rgba), block (index,total).
- `stop()` requests cancellation between GPU operations, and `free()`
  releases the JS engine (call after generation settles).

ABI 1 performs **one text-conditioned causal rollout**. It does not import
previous shot state, reference images, I2V, or mid-rollout prompt changes.
Gia Cinema buffers decoded frames for WebM export, capped at 256MiB; genuinely
long productions will need streaming encode/mux and explicit inter-shot state.
No GPU inference or cinematic continuity claims are established by this source
change or its mocked browser integration tests.
