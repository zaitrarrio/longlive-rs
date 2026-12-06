"""LongLive checkpoints (.pt) -> Diffusers-named safetensors, no torch.

    python3 -I scripts/convert_longlive.py longlive_base.pt longlive-1.3b-base.safetensors
    python3 -I scripts/convert_longlive.py lora.pt longlive-1.3b-lora.safetensors
    python3 -I scripts/convert_longlive.py model_bf16.pt longlive2-5b.safetensors
    python3 -I scripts/convert_longlive.py adapter_model.safetensors plug-few-step.safetensors
    python3 -I scripts/convert_longlive.py dit-0001.safetensors dit-0002.safetensors dit.safetensors

LongLive 1.0 (huggingface.co/Efficient-Large-Model/LongLive-1.3B, cc-by-nc-sa-4.0)
ships `longlive_base.pt` (the Wan2.1-T2V-1.3B causal generator under
`generator`; `use_ema: false` in every release config, so `generator` is
taken before `generator_ema`) and `lora.pt` (`generator_lora`: PEFT pairs,
rank 256, alpha 256, on every linear of every attention block). LongLive 2.0
(Efficient-Large-Model/LongLive-2.0-5B, NVIDIA Open Model License, Wan2.2-TI2V-5B) ships the merged bf16
generator `model_bf16.pt` and, in training layouts, the same two-file form
(rank 128 / alpha 128). LongLive-Plug's `generator_lora` adapters convert the
same way; their released `adapter_model.safetensors` files (and native-named
downstream DiT shards for `longlive plug`) convert from safetensors, bytes
copied as they are. `longlive_core::lora` also reads native / PEFT adapter
keys directly, so converting an adapter is optional.

Keys are renamed exactly as `convert_self_forcing.py` does (original Wan ->
Diffusers `WanTransformer3DModel`); LoRA pairs become
`<diffusers module>.lora_A.weight` / `.lora_B.weight`, which `longlive
long --lora` / `longlive plug` merges into the base weights in f32 at load
(`longlive_core::lora`). The pickle reader resolves only tensor rebuilds
(the same restricted unpickler), so an untrusted checkpoint cannot run code.
Pass `--state KEY` to pick another top-level entry. The output's
`__metadata__.license` is `--license TEXT`, else a pointer to the source
model card: the releases differ (LongLive-1.3B cc-by-nc-sa-4.0,
LongLive-2.0-5B the NVIDIA Open Model License, the Plug adapters
apache-2.0), so the converter never asserts one.
"""
import importlib.util
import pathlib
import sys

here = pathlib.Path(__file__).resolve().with_name("convert_self_forcing.py")
spec = importlib.util.spec_from_file_location("convert_self_forcing", here)
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)

PREFER = ("generator", "generator_ema", "generator_lora", "model", "state_dict")

if __name__ == "__main__":
    args = sys.argv[1:]
    prefer = PREFER
    license = "see the source model card"
    if "--license" in args:
        i = args.index("--license")
        license = args[i + 1]
        del args[i:i + 2]
    if "--state" in args:
        i = args.index("--state")
        prefer = (args[i + 1],)
        del args[i:i + 2]
    if args and args[0].endswith(".safetensors"):
        if len(args) < 2:
            sys.exit(__doc__)
        sf.convert_safetensors(args[:-1], args[-1], license=license)
        sys.exit(0)
    if len(args) != 2:
        sys.exit(__doc__)
    sf.main(args[0], args[1], prefer=prefer, license=license)
