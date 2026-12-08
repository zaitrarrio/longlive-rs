// fw_dup_up3d: diffusers DupUp3D (+ a residual) over a frame-major `[t, c, h,
// w]` volume, the inverse rearrangement of avg_down3d.wgsl: channels repeated
// `repeats` times, depth-to-space by (st, sh, sw) (output channel co at frame
// T·st + kt, row y·sh + kh, column x·sw + kw reads input channel
// (((co·st + kt)·sh + kh)·sw + kw) / repeats), the first `drop` frames
// dropped, plus `add` when given. One thread per output element of `[ot, co,
// oh, ow]`.
struct P { c: u32, h: u32, w: u32, st: u32, sh: u32, sw: u32, repeats: u32, drop: u32,
           co: u32, ot: u32, has_add: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> add: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let id = wg_index(wid, nwg) * 256u + lid.x;
    let oh = p.h * p.sh;
    let ow = p.w * p.sw;
    if (id >= p.ot * p.co * oh * ow) { return; }
    let xo = id % ow;
    let r = id / ow;
    let yo = r % oh;
    let cc = (r / oh) % p.co;
    let tf = r / (oh * p.co) + p.drop;
    let ti = tf / p.st;
    let kt = tf % p.st;
    let ci = (((cc * p.st + kt) * p.sh + yo % p.sh) * p.sw + xo % p.sw) / p.repeats;
    var v = x[((ti * p.c + ci) * p.h + yo / p.sh) * p.w + xo / p.sw];
    if (p.has_add != 0u) { v = v + add[id]; }
    out[id] = v;
}
