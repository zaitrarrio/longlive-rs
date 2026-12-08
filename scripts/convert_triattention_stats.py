"""TriAttention calibration stats (.pt) -> safetensors for `longlive long --kv-compress`, no torch.

    python3 -I scripts/convert_triattention_stats.py \
        /path/to/triattention/longlive/assets/calibration_stats_81f.pt \
        assets/triattention/longlive-1.3b-calibration-81f.safetensors

TriAttention (WeianMao/triattention, Apache-2.0) scores every cached key
against the model's mean query per layer, head and RoPE frequency pair. Its
released calibration (`longlive/assets/calibration_stats_81f.pt`, from
LongLive 1.0's Wan2.1-T2V-1.3B over 81-frame clips) is a torch zip whose
`q_mean_real` / `q_mean_imag` are the real and imaginary strided views
`[30, 12, 64]` (stride 1536, 128, 2; offsets 0 / 1) of one interleaved
complex storage, `q_abs_mean` a contiguous `[30, 12, 64]` and `token_count` a
`[30]` f64. The output holds the three `[layers, heads, freq]` f32 tensors
contiguous under the same names (`longlive_core::triattn::TriStats::load`),
`token_count` as it is, and the pickle's `metadata` in `__metadata__`.

The pickle reader resolves only `_rebuild_tensor_v2` on typed storages (with
strides, unlike `convert_longlive.py`'s), `collections.OrderedDict` and
plain Python values: an untrusted file cannot run code.
"""
import collections
import json
import pathlib
import pickle
import struct
import sys
import zipfile

import numpy as np

DTYPES = {"FloatStorage": ("F32", np.float32, 4), "DoubleStorage": ("F64", np.float64, 8)}


class Lazy:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, int(offset), tuple(size), tuple(stride)


def rebuild(storage, offset, size, stride, *_):
    return Lazy(storage, offset, size, stride)


class Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (mod, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return rebuild
        if mod == "torch" and name in DTYPES:
            return name
        raise pickle.UnpicklingError(f"refusing global {mod}.{name}")

    def persistent_load(self, pid):
        kind, cls, key, _loc, n = pid
        if kind != "storage" or cls not in DTYPES:
            raise pickle.UnpicklingError(f"unexpected storage {pid}")
        return (cls, key, int(n))


def load(path):
    with zipfile.ZipFile(path) as z:
        pkl = [n for n in z.namelist() if n.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise SystemExit(f"{path}: expected one data.pkl, found {pkl}")
        prefix = pkl[0][: -len("data.pkl")]
        with z.open(pkl[0]) as f:
            obj = Unpickler(f).load()

        def materialize(t):
            cls, key, n = t.storage
            _, dt, nb = DTYPES[cls]
            raw = z.read(f"{prefix}data/{key}")
            if len(raw) != n * nb:
                raise SystemExit(f"storage {key}: {len(raw)} bytes for {n} {cls}")
            flat = np.frombuffer(raw, dtype=dt)
            strides = tuple(s * nb for s in t.stride)
            view = np.lib.stride_tricks.as_strided(flat[t.offset:], shape=t.size, strides=strides)
            return np.ascontiguousarray(view)

        return {k: (materialize(v) if isinstance(v, Lazy) else v) for k, v in obj.items()}


def write_safetensors(dst, tensors, metadata):
    header, blobs, off = {"__metadata__": metadata}, [], 0
    for k in sorted(tensors):
        a = tensors[k]
        dt = {np.dtype(np.float32): "F32", np.dtype(np.float64): "F64"}[a.dtype]
        b = a.tobytes()
        header[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(dst, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def main(src, dst):
    obj = load(src)
    meta = {str(k): str(v) for k, v in obj.get("metadata", {}).items()}
    tensors = {}
    for name in ("q_mean_real", "q_mean_imag", "q_abs_mean"):
        a = obj[name]
        if a.ndim != 3 or a.dtype != np.float32:
            raise SystemExit(f"{name}: {a.shape} {a.dtype}, expected a [layers, heads, freq] f32")
        tensors[name] = a
    if "token_count" in obj:
        tensors["token_count"] = obj["token_count"]
    shapes = {tensors[n].shape for n in ("q_mean_real", "q_mean_imag", "q_abs_mean")}
    if len(shapes) != 1:
        raise SystemExit(f"shapes differ: {shapes}")
    meta["source"] = pathlib.Path(src).name
    meta["format"] = "triattention-stats"
    pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True)
    write_safetensors(dst, tensors, meta)
    (layers, heads, freq) = tensors["q_mean_real"].shape
    print(f"{dst}: {layers} layers × {heads} heads × {freq} frequencies; metadata {meta}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
