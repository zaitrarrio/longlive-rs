// fw_avg_down3d: diffusers AvgDown3D (+ a residual) over a frame-major `[t, c,
// h, w]` volume: `front` zero frames, space-to-depth by (st, sh, sw) (channel
// ((ci·st + kt)·sh + kh)·sw + kw), the mean of every `group` consecutive
// channels, plus `add` when given. One thread per output element of `[ot, co,
// oh, ow]`.
struct P { c: u32, t: u32, h: u32, w: u32, st: u32, sh: u32, sw: u32, group: u32,
           front: u32, co: u32, ot: u32, has_add: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> add: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let id = wg_index(wid, nwg) * 256u + lid.x;
    let oh = p.h / p.sh;
    let ow = p.w / p.sw;
    if (id >= p.ot * p.co * oh * ow) { return; }
    let xo = id % ow;
    let r = id / ow;
    let yo = r % oh;
    let cc = (r / oh) % p.co;
    let to = r / (oh * p.co);
    var acc = 0.0;
    for (var j = 0u; j < p.group; j = j + 1u) {
        let ch = cc * p.group + j;
        let kw = ch % p.sw;
        let kh = (ch / p.sw) % p.sh;
        let kt = (ch / (p.sw * p.sh)) % p.st;
        let ci = ch / (p.sw * p.sh * p.st);
        let tp = to * p.st + kt;
        if (tp >= p.front) {
            acc = acc + x[(((tp - p.front) * p.c + ci) * p.h + yo * p.sh + kh) * p.w + xo * p.sw + kw];
        }
    }
    var v = acc / f32(p.group);
    if (p.has_add != 0u) { v = v + add[id]; }
    out[id] = v;
}
