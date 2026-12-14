#!/bin/bash
# longlive-rs: a LongLive 1.0 clip on the TPU, then upload and delete this VM.
G=gs://<bucket>/<run>
NAME=$(curl -sf -H Metadata-Flavor:Google <url>
ZONE=$(curl -sf -H Metadata-Flavor:Google <url> | awk -F/ '{print $NF}')
export HOME=/root
W=/opt/llclip; mkdir -p $W/w; cd $W
exec > >(tee -a $W/startup.log) 2>&1
up() { gcloud storage cp -q $W/*.log $W/*.mp4 $W/*.jpg $G/ 2>/dev/null; }
selfdelete() { up; gcloud compute tpus tpu-vm delete "$NAME" --zone="$ZONE" --quiet --async; }
( sleep 10800; echo BACKSTOP; selfdelete ) &
( while sleep 60; do up >/dev/null 2>&1; done ) &
set -x
date -u; nproc; free -g; df -h /
export DEBIAN_FRONTEND=noninteractive
apt-get update -q && apt-get install -yq build-essential pkg-config curl ffmpeg
curl -sSf <url> | sh -s -- -y --profile minimal; . /root/.cargo/env; cargo --version
python3 -m pip install -q -U libtpu huggingface_hub
gcloud storage cp $G/src.tgz . && mkdir src && tar xzf src.tgz -C src
( cd src && cargo build --release -p longlive-cli 2>&1 | tail -3 ) &
BUILD=$!
t0=$(date +%s)
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Efficient-Large-Model/LongLive-1.3B", revision="cda9138d93872ef109d9a74c270184eb3a5acc6e", allow_patterns=["models/longlive_base.pt","models/lora.pt"], local_dir="/opt/llclip/w/longlive-1.3b")
snapshot_download("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", revision="0fad780a534b6463e45facd96134c9f345acfa5b", allow_patterns=["model_index.json","tokenizer/*","text_encoder/*","vae/*"], local_dir="/opt/llclip/w/wan21-t2v-1.3b")
PY
echo "download $(($(date +%s)-t0)) s"; du -sh w/*
python3 -I src/scripts/convert_longlive.py w/longlive-1.3b/models/longlive_base.pt w/longlive-1.3b.safetensors
python3 -I src/scripts/convert_longlive.py w/longlive-1.3b/models/lora.pt w/longlive-1.3b-lora.safetensors
rm -rf w/longlive-1.3b; ls -l w
wait $BUILD
B=$W/src/target/release/longlive
run() { tag=$1; shift; (time env LONGLIVE_PROFILE=1 $B long --backend tpu --variant longlive --transformer w/longlive-1.3b.safetensors --lora w/longlive-1.3b-lora.safetensors --text-encoder w/wan21-t2v-1.3b/text_encoder --tokenizer w/wan21-t2v-1.3b/tokenizer/tokenizer.json --decoder vae --vae w/wan21-t2v-1.3b/vae --prompt "a fox running through snow" --seed 1 --out $W/$tag.y4m "$@") > $W/$tag.log 2>&1; echo "exit $?" >> $W/$tag.log; ffmpeg -loglevel error -y -i $W/$tag.y4m -c:v libx264 -crf 18 -pix_fmt yuv420p $W/$tag.mp4; ffmpeg -loglevel error -y -i $W/$tag.y4m -vf "select=not(mod(n\,10)),scale=416:-1,tile=3x3" -frames:v 1 $W/$tag-sheet.jpg; up; }
run ll1-fox-tpu --frames 81
echo DONE; date -u
selfdelete
