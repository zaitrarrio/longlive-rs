"""Write and upload the rental's bootstrap script; print the onstart line.

    LONGLIVE_RUN=vast-20261103-1445 LONGLIVE_WEIGHTS="-v longlive2" python3 make_boot.py BIN_KEY

The bootstrap installs curl / Vulkan / X11-GL libs / ffmpeg, fetches the
longlive binary from `<run>/BIN_KEY`, then the weights with the binary's own
`longlive weights fetch LONGLIVE_WEIGHTS --dir /w` (default `-v longlive`;
any `-v VARIANT` / `--tree TREE[:GLOB,…]` of `crates/longlive-cli/src/
weights.tsv`): trees land at /w/<tree>, the table's R2 trees through a
presigned plan (scripts/weights/plan.py; R2 egress is free, Vast bills the
download per GB; ranged, parallel, resumable, SHA-256 checked where the tree lists sums), the rest from
the Hub; a failed fetch runs once more and resumes. Then it runs
`<run>/cmd/N.sh` for N = 1..40 as they appear, uploading `<run>/out/N.log`
after each. The X11/GL libraries matter: without them NVIDIA's Vulkan ICD
(libGLX_nvidia) fails to load and wgpu silently falls back to llvmpipe.
"""
import importlib.util, json, os, shlex, sys
exec(open(os.path.join(os.path.dirname(__file__), "r2.py")).read())
run = os.environ["LONGLIVE_RUN"]; B = os.environ.get("LONGLIVE_BUCKET", "longlive-runs"); EXP = 6 * 3600
get = lambda b, k: s3.generate_presigned_url("get_object", Params={"Bucket": b, "Key": k}, ExpiresIn=EXP)
put = lambda k: s3.generate_presigned_url("put_object", Params={"Bucket": B, "Key": k}, ExpiresIn=EXP)
wargs = os.environ.get("LONGLIVE_WEIGHTS", "-v longlive").split()
spec = importlib.util.spec_from_file_location("wplan", os.path.join(os.path.dirname(__file__), "..", "weights", "plan.py"))
wplan = importlib.util.module_from_spec(spec); spec.loader.exec_module(wplan)
plan = wplan.table_plan(s3, os.environ.get("LONGLIVE_WEIGHTS_TABLE", wplan.TABLE), wargs, hours=8) if wargs else {}
a = " ".join(shlex.quote(x) for x in wargs)
wf = f"/w/longlive-bin weights fetch {a} --dir /w --plan /root/plan.json -j 32 --progress 30"
N = 40
L = ["#!/bin/bash", "set -u", "LOG=/root/boot.log", "exec >>$LOG 2>&1",
     f"LOGPUT={shlex.quote(put(run + '/boot.log'))}",
     'up() { curl -s -X PUT --upload-file "$1" "$2" >/dev/null; }',
     '(while true; do sleep 20; up $LOG "$LOGPUT"; done) &',
     'echo "== boot $(date -u)"', "nvidia-smi", "free -g; nproc; df -h /",
     "export DEBIAN_FRONTEND=noninteractive",
     "apt-get update -qq && apt-get install -y -qq curl ca-certificates libvulkan1 vulkan-tools ffmpeg "
     "libx11-6 libxext6 libegl1 libgl1 libglvnd0 >/dev/null && echo 'apt ok'",
     "mkdir -p /w",
     f"curl -sf -o /w/longlive-bin {shlex.quote(get(B, run + '/' + sys.argv[1]))} && chmod +x /w/longlive-bin && echo 'binary ok'"]
if wargs:
    L += ["(umask 077; cat > /root/plan.json) <<'EOF2'", json.dumps(plan), "EOF2", "T0=$(date +%s)",
          # A second run fetches only what the first left (ranges are recorded).
          f"{wf} || {{ echo 'weights fetch failed: once more'; {wf}; }} || echo 'FAILED weights fetch'",
          f'/w/longlive-bin weights {a} --dir /w; echo "weights fetch in $(( $(date +%s) - T0 ))s"']
L += [
      'up $LOG "$LOGPUT"', "echo READY",
      "CMD=(" + " ".join(shlex.quote(get(B, f"{run}/cmd/{i}.sh")) for i in range(1, N + 1)) + ")",
      "OUT=(" + " ".join(shlex.quote(put(f"{run}/out/{i}.log")) for i in range(1, N + 1)) + ")",
      f"for i in $(seq 0 {N - 1}); do",
      '  until curl -sf -o /root/cmd.sh "${CMD[$i]}"; do sleep 10; done',
      '  echo "== cmd $((i+1)) $(date -u)"',
      '  (cd /w && timeout 3000 bash /root/cmd.sh) > /root/out.log 2>&1; echo "exit $?" >> /root/out.log',
      '  up /root/out.log "${OUT[$i]}"; up $LOG "$LOGPUT"', "done"]
path = "/tmp/longlive-boot.sh"
open(path, "w").write("\n".join(L) + "\n")
s3.upload_file(path, B, run + "/boot.sh")
url = get(B, run + "/boot.sh")
print("export DEBIAN_FRONTEND=noninteractive; (apt-get update -qq && apt-get install -y -qq curl ca-certificates) >/root/pre.log 2>&1; "
      f"curl -sf -o /root/boot.sh '{url}' && nohup bash /root/boot.sh >/dev/null 2>&1 &")
