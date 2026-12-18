#!/bin/sh
# Build tree only. Reuse upstream queue polling and heartbeat implementation.
# Refuse a source revision without the audited protocol entry points.
set -eu
src=crates/longlive-cli/src/worker.rs
grep -q '^struct Env {' "$src"
grep -q '^/// A file name inside the job directory' "$src"
grep -q 'let result = run_job(&id, &job\["input"\], &work_root);' "$src"
cp deploy/gia/weights.rs crates/longlive-cli/src/gia-weights.rs
# sha2 0.10.9 is already pinned transitively in the workspace lock.
sed -i '/^\[dependencies\]/a sha2 = "=0.10.9"' crates/longlive-cli/Cargo.toml
sed -i '/^name = "longlive-cli"$/,/^]$/{ /^ "serde_json",$/a\ "sha2",
}' Cargo.lock
cp deploy/gia/diagnostics.rs crates/longlive-cli/src/gia-diagnostics.rs
cp deploy/gia/gia.rs crates/longlive-cli/src/gia.rs
{
cat <<'RS'
use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
#[path = "gia.rs"]
mod gia;
use gia::run_job;
RS
sed -n '/^const VERSION:/,/^\/\/\/ A file name inside the job directory/{ /^\/\/\/ A file name inside the job directory/!p; }' "$src"
} > "$src.new"
grep -q '^pub fn run(' "$src.new"
if grep -Fq 'input["args"]' "$src.new"; then exit 1; fi
mv "$src.new" "$src"
