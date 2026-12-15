"""Test executor for longlive-rs's TPU backend (`crates/longlive-tpu/src/bridge.rs`).

Compiles the backend's StableHLO programs with jaxlib's CPU client and runs
them, so `cargo test -p longlive-tpu` can hold every op program to the CPU
reference on a machine without a PJRT plugin. Protocol (stdin / stdout): one
header line per request, then its payload; replies are `ok …` (`ok bytes N`
followed by N bytes for a download) or `err N` followed by N bytes of message.

Needs `pip install "jax[cpu]"` (checked with jax / jaxlib 0.12.1).
"""

import sys

import jax
import ml_dtypes
import numpy as np
from jax._src import xla_bridge
from jax._src.lib import xla_client as xc

DTYPES = {
    "f32": np.float32,
    "bf16": ml_dtypes.bfloat16,
    "u32": np.uint32,
    "s32": np.int32,
}


def main():
    be = xla_bridge.get_backend("cpu")
    dev = be.devices()[0]
    devs = xc.DeviceList((dev,))
    rx, tx = sys.stdin.buffer, sys.stdout.buffer
    arrays, exes, nid = {}, {}, [0]

    def new(store, v):
        nid[0] += 1
        store[nid[0]] = v
        return nid[0]

    def ok(*words, payload=None):
        tx.write(("ok " + " ".join(str(w) for w in words) + "\n").encode())
        if payload is not None:
            tx.write(payload)
        tx.flush()

    while True:
        line = rx.readline()
        if not line:
            return
        w = line.decode().split()
        cmd = w[0]
        try:
            if cmd == "hello":
                ok(jax.__version__)
            elif cmd == "quit":
                return
            elif cmd == "compile":
                n, outs = int(w[1]), int(w[2])
                text = rx.read(n).decode()
                exe = be.compile_and_load(text, devs, xc.CompileOptions())
                ok(new(exes, (exe, outs)))
            elif cmd == "upload":
                dt, nd = DTYPES[w[1]], int(w[2])
                dims = [int(x) for x in w[3 : 3 + nd]]
                nbytes = int(w[3 + nd])
                data = np.frombuffer(rx.read(nbytes), dtype=dt).reshape(dims)
                ok(new(arrays, jax.device_put(data, dev)))
            elif cmd == "exec":
                exe, outs = exes[int(w[1])]
                args = [arrays[int(x)] for x in w[3 : 3 + int(w[2])]]
                res = exe.execute(args)
                assert len(res) == outs, (len(res), outs)
                ok(len(res), *[new(arrays, r) for r in res])
            elif cmd == "download":
                b = np.asarray(arrays[int(w[1])]).tobytes()
                ok("bytes", len(b), payload=b)
            elif cmd == "free":
                arrays.pop(int(w[1]), None)
            elif cmd == "freeexe":
                exes.pop(int(w[1]), None)
            elif cmd == "sync":
                for a in arrays.values():
                    if not a.is_deleted():
                        a.block_until_ready()
                ok()
            else:
                raise ValueError(f"unknown command {cmd}")
        except Exception as e:  # reported to the caller, who panics with it
            msg = f"{type(e).__name__}: {e}".encode()
            tx.write(f"err {len(msg)}\n".encode() + msg)
            tx.flush()


if __name__ == "__main__":
    main()
