#!/bin/bash
# longlive-rs TPU check: build, run check --backend tpu, upload logs, delete this VM.
G=gs://<bucket>/<run>
NAME=$(curl -sf -H Metadata-Flavor:Google <url>
export HOME=/root
ZONE=$(curl -s -H Metadata-Flavor:Google <url> | awk -F/ '{print $NF}')
W=/opt/llcheck; mkdir -p $W; cd $W
exec > >(tee -a $W/startup.log) 2>&1
selfdelete() { gcloud storage cp $W/*.log $G/ || true; gcloud compute tpus tpu-vm delete "$NAME" --zone="$ZONE" --quiet --async; }
( sleep 10800; echo BACKSTOP; selfdelete ) &
( while sleep 60; do gcloud storage cp -q $W/*.log $G/ >/dev/null 2>&1; done ) &
set -x
date -u; uname -a; ls -l /dev/accel* /dev/vfio 2>&1
export DEBIAN_FRONTEND=noninteractive
apt-get update -q && apt-get install -yq build-essential pkg-config curl
curl -sSf <url> | sh -s -- -y --profile minimal
. /root/.cargo/env; cargo --version || exit_now=1
python3 -m pip install -U libtpu 2>&1 | tail -2; python3 -m pip show libtpu | head -2; python3 --version
python3 -c "import libtpu, os; print(libtpu.__file__)"
gcloud storage cp $G/src.tgz . && mkdir src && tar xzf src.tgz -C src && cd src
cargo build --release -p longlive-cli 2>&1 | tail -5
B=$W/src/target/release/longlive
(time $B check --backend tpu) > $W/check_bf16.log 2>&1; echo "exit $?" >> $W/check_bf16.log
(time env LONGLIVE_TPU_F32=1 $B check --backend tpu) > $W/check_f32.log 2>&1; echo "exit $?" >> $W/check_f32.log
echo DONE; date -u
selfdelete
