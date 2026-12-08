// fw_kv4_amax: the first pass of a 4-bit K/V cache block's maximum
// (longlive_core::quant::kv4_quantize): max |bf16(x)| over rows
// [from, from + len) of every head of x ([heads, n, d]). Workgroup g reduces
// the block's elements [g·chunk, (g+1)·chunk) into part[g]; nv_amax.wgsl
// reduces the partials. A tree in workgroup memory, no atomics.
struct P { heads: u32, n: u32, row0: u32, len: u32, d: u32, chunk: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> part: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let g = wg_index(wid, nwg);
    let per = p.len * p.d;
    let total = p.heads * per;
    let start = g * p.chunk;
    let end = min(start + p.chunk, total);
    var m = 0.0;
    for (var i = start + lid.x; i < end; i = i + 256u) {
        let h = i / per;
        let v = abs(bf16_round(x[(h * p.n + p.row0) * p.d + (i - h * per)]));
        if (v > m || v != v) { m = v; }
    }
    red[lid.x] = m;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            let o = red[lid.x + s];
            if (o > red[lid.x] || o != o) { red[lid.x] = o; }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) { part[g] = red[0]; }
}
