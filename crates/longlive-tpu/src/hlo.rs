//! A small StableHLO text emitter: one function, SSA values with static
//! shapes, the handful of ops the backend's programs need. The text is the
//! MLIR pretty form PJRT plugins parse (`format = "mlir"`).

use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
    F32,
    Bf16,
    U32,
    I32,
    Pred,
}

impl Ty {
    fn mlir(self) -> &'static str {
        match self {
            Ty::F32 => "f32",
            Ty::Bf16 => "bf16",
            Ty::U32 => "ui32",
            Ty::I32 => "i32",
            Ty::Pred => "i1",
        }
    }
    fn is_float(self) -> bool {
        matches!(self, Ty::F32 | Ty::Bf16)
    }
}

/// An SSA value.
#[derive(Debug, Clone, PartialEq)]
pub struct V {
    name: String,
    pub ty: Ty,
    pub shape: Vec<usize>,
}

impl V {
    pub fn tt(&self) -> String {
        tensor(self.ty, &self.shape)
    }
    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }
}

pub fn tensor(ty: Ty, shape: &[usize]) -> String {
    let mut s = String::from("tensor<");
    for d in shape {
        write!(s, "{d}x").unwrap();
    }
    s.push_str(ty.mlir());
    s.push('>');
    s
}

fn list(v: &[usize]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Comparison direction for [`Fun::cmp`].
#[derive(Debug, Clone, Copy)]
pub enum Cmp {
    Eq,
    Lt,
    Ge,
    Gt,
}

pub struct Fun {
    params: Vec<(V, Option<usize>)>,
    body: String,
    next: usize,
}

impl Default for Fun {
    fn default() -> Self {
        Self::new()
    }
}

impl Fun {
    pub fn new() -> Self {
        Fun {
            params: Vec::new(),
            body: String::new(),
            next: 0,
        }
    }

    /// A parameter; `alias` names the output that may reuse its memory
    /// (`tf.aliasing_output`: the argument is donated).
    pub fn param(&mut self, ty: Ty, shape: &[usize], alias: Option<usize>) -> V {
        let v = V {
            name: format!("%arg{}", self.params.len()),
            ty,
            shape: shape.to_vec(),
        };
        self.params.push((v.clone(), alias));
        v
    }

    /// Mark parameter `v` as donated to output `out`.
    pub fn alias(&mut self, v: &V, out: usize) {
        for (p, a) in self.params.iter_mut() {
            if p.name == v.name {
                *a = Some(out);
            }
        }
    }

    fn fresh(&mut self, ty: Ty, shape: &[usize]) -> V {
        let v = V {
            name: format!("%{}", self.next),
            ty,
            shape: shape.to_vec(),
        };
        self.next += 1;
        v
    }

    fn emit(&mut self, v: &V, rhs: std::fmt::Arguments<'_>) {
        writeln!(self.body, "    {} = {}", v.name, rhs).unwrap();
    }

    /// The module text, returning `outs`.
    pub fn finish(self, outs: &[&V]) -> String {
        let mut s = String::from(
            "module @longlive attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n  func.func public @main(",
        );
        for (i, (p, alias)) in self.params.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            write!(s, "{}: {}", p.name, p.tt()).unwrap();
            if let Some(o) = alias {
                write!(s, " {{tf.aliasing_output = {o} : i32}}").unwrap();
            }
        }
        s.push_str(") -> (");
        s.push_str(&outs.iter().map(|o| o.tt()).collect::<Vec<_>>().join(", "));
        s.push_str(") {\n");
        s.push_str(&self.body);
        writeln!(
            s,
            "    return {} : {}",
            outs.iter()
                .map(|o| o.name.clone())
                .collect::<Vec<_>>()
                .join(", "),
            outs.iter().map(|o| o.tt()).collect::<Vec<_>>().join(", ")
        )
        .unwrap();
        s.push_str("  }\n}\n");
        s
    }

    // ---- constants ----------------------------------------------------------

    /// A constant tensor filled with `x` (exact: f32 bits in hex).
    pub fn splat(&mut self, ty: Ty, shape: &[usize], x: f64) -> V {
        let lit = match ty {
            Ty::F32 => format!("0x{:08X}", (x as f32).to_bits()),
            Ty::Bf16 => format!("0x{:04X}", half::bf16::from_f64(x).to_bits()),
            Ty::U32 => format!("{}", x as u32),
            Ty::I32 => format!("{}", x as i32),
            Ty::Pred => (if x != 0.0 { "true" } else { "false" }).to_string(),
        };
        let v = self.fresh(ty, shape);
        let t = v.tt();
        self.emit(&v, format_args!("stablehlo.constant dense<{lit}> : {t}"));
        v
    }

    pub fn scalar(&mut self, ty: Ty, x: f64) -> V {
        self.splat(ty, &[], x)
    }

    pub fn iota(&mut self, ty: Ty, shape: &[usize], dim: usize) -> V {
        let v = self.fresh(ty, shape);
        let t = v.tt();
        self.emit(&v, format_args!("stablehlo.iota dim = {dim} : {t}"));
        v
    }

    // ---- shape -----------------------------------------------------------------

    pub fn convert(&mut self, x: &V, ty: Ty) -> V {
        if x.ty == ty {
            return x.clone();
        }
        let v = self.fresh(ty, &x.shape);
        let (a, b, n) = (x.tt(), v.tt(), x.name.clone());
        self.emit(&v, format_args!("stablehlo.convert {n} : ({a}) -> {b}"));
        v
    }

    /// Reinterpret the bits (same width).
    pub fn bitcast(&mut self, x: &V, ty: Ty) -> V {
        if x.ty == ty {
            return x.clone();
        }
        let v = self.fresh(ty, &x.shape);
        let (a, b, n) = (x.tt(), v.tt(), x.name.clone());
        self.emit(
            &v,
            format_args!("stablehlo.bitcast_convert {n} : ({a}) -> {b}"),
        );
        v
    }

    pub fn reshape(&mut self, x: &V, shape: &[usize]) -> V {
        assert_eq!(
            x.elems(),
            shape.iter().product::<usize>(),
            "reshape {:?} -> {shape:?}",
            x.shape
        );
        if x.shape == shape {
            return x.clone();
        }
        let v = self.fresh(x.ty, shape);
        let (a, b, n) = (x.tt(), v.tt(), x.name.clone());
        self.emit(&v, format_args!("stablehlo.reshape {n} : ({a}) -> {b}"));
        v
    }

    pub fn transpose(&mut self, x: &V, perm: &[usize]) -> V {
        if perm.iter().enumerate().all(|(i, &p)| i == p) {
            return x.clone();
        }
        let shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
        let v = self.fresh(x.ty, &shape);
        let (a, b, n) = (x.tt(), v.tt(), x.name.clone());
        self.emit(
            &v,
            format_args!(
                "stablehlo.transpose {n}, dims = [{}] : ({a}) -> {b}",
                list(perm)
            ),
        );
        v
    }

    /// `broadcast_in_dim`: operand dim `i` becomes result dim `dims[i]`.
    pub fn bcast(&mut self, x: &V, shape: &[usize], dims: &[usize]) -> V {
        if x.shape == shape {
            return x.clone();
        }
        let v = self.fresh(x.ty, shape);
        let (a, b, n) = (x.tt(), v.tt(), x.name.clone());
        self.emit(
            &v,
            format_args!(
                "stablehlo.broadcast_in_dim {n}, dims = [{}] : ({a}) -> {b}",
                list(dims)
            ),
        );
        v
    }

    /// Static slice `[start, limit)` per dim, stride 1.
    pub fn slice(&mut self, x: &V, start: &[usize], limit: &[usize]) -> V {
        assert_eq!(start.len(), x.shape.len());
        if start.iter().all(|&s| s == 0) && limit == x.shape.as_slice() {
            return x.clone();
        }
        for i in 0..start.len() {
            assert!(
                start[i] <= limit[i] && limit[i] <= x.shape[i],
                "slice {start:?}..{limit:?} of {:?}",
                x.shape
            );
        }
        let shape: Vec<usize> = start.iter().zip(limit).map(|(s, l)| l - s).collect();
        let v = self.fresh(x.ty, &shape);
        let (a, b, n) = (x.tt(), v.tt(), x.name.clone());
        let r = start
            .iter()
            .zip(limit)
            .map(|(s, l)| format!("{s}:{l}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.emit(&v, format_args!("stablehlo.slice {n} [{r}] : ({a}) -> {b}"));
        v
    }

    /// A flat prefix `[0, n)` of a 1-D value.
    pub fn prefix(&mut self, x: &V, n: usize) -> V {
        self.slice(x, &[0], &[n])
    }

    /// `dynamic_slice` with scalar i32 starts.
    pub fn dslice(&mut self, x: &V, starts: &[&V], sizes: &[usize]) -> V {
        assert_eq!(starts.len(), x.shape.len());
        let v = self.fresh(x.ty, sizes);
        let mut args = x.name.clone();
        let mut tys = x.tt();
        for s in starts {
            write!(args, ", {}", s.name).unwrap();
            write!(tys, ", {}", s.tt()).unwrap();
        }
        let b = v.tt();
        self.emit(
            &v,
            format_args!(
                "stablehlo.dynamic_slice {args}, sizes = [{}] : ({tys}) -> {b}",
                list(sizes)
            ),
        );
        v
    }

    /// `dynamic_update_slice` with scalar i32 starts.
    pub fn dus(&mut self, x: &V, upd: &V, starts: &[&V]) -> V {
        assert_eq!(starts.len(), x.shape.len());
        assert_eq!(x.ty, upd.ty, "dus types");
        if upd.shape == x.shape {
            return upd.clone();
        }
        let v = self.fresh(x.ty, &x.shape);
        let mut args = format!("{}, {}", x.name, upd.name);
        let mut tys = format!("{}, {}", x.tt(), upd.tt());
        for s in starts {
            write!(args, ", {}", s.name).unwrap();
            write!(tys, ", {}", s.tt()).unwrap();
        }
        let b = v.tt();
        self.emit(
            &v,
            format_args!("stablehlo.dynamic_update_slice {args} : ({tys}) -> {b}"),
        );
        v
    }

    pub fn pad(&mut self, x: &V, low: &[usize], high: &[usize]) -> V {
        if low.iter().chain(high).all(|&p| p == 0) {
            return x.clone();
        }
        let zero = self.scalar(x.ty, 0.0);
        let shape: Vec<usize> = (0..x.shape.len())
            .map(|i| x.shape[i] + low[i] + high[i])
            .collect();
        let v = self.fresh(x.ty, &shape);
        let (a, b, n, z, zt) = (x.tt(), v.tt(), x.name.clone(), zero.name.clone(), zero.tt());
        let interior = vec![0; low.len()];
        self.emit(
            &v,
            format_args!(
                "stablehlo.pad {n}, {z}, low = [{}], high = [{}], interior = [{}] : ({a}, {zt}) -> {b}",
                list(low),
                list(high),
                list(&interior)
            ),
        );
        v
    }

    pub fn concat(&mut self, xs: &[&V], dim: usize) -> V {
        if xs.len() == 1 {
            return xs[0].clone();
        }
        let mut shape = xs[0].shape.clone();
        shape[dim] = xs.iter().map(|x| x.shape[dim]).sum();
        let v = self.fresh(xs[0].ty, &shape);
        let args = xs
            .iter()
            .map(|x| x.name.clone())
            .collect::<Vec<_>>()
            .join(", ");
        let tys = xs.iter().map(|x| x.tt()).collect::<Vec<_>>().join(", ");
        let b = v.tt();
        self.emit(
            &v,
            format_args!("stablehlo.concatenate {args}, dim = {dim} : ({tys}) -> {b}"),
        );
        v
    }

    // ---- elementwise -------------------------------------------------------------

    fn op2(&mut self, op: &str, a: &V, b: &V) -> V {
        assert_eq!(a.shape, b.shape, "{op}: shapes");
        assert_eq!(a.ty, b.ty, "{op}: types");
        let v = self.fresh(a.ty, &a.shape);
        let (an, bn, t) = (a.name.clone(), b.name.clone(), a.tt());
        self.emit(&v, format_args!("stablehlo.{op} {an}, {bn} : {t}"));
        v
    }

    fn op1(&mut self, op: &str, x: &V) -> V {
        let v = self.fresh(x.ty, &x.shape);
        let (n, t) = (x.name.clone(), x.tt());
        self.emit(&v, format_args!("stablehlo.{op} {n} : {t}"));
        v
    }

    pub fn add(&mut self, a: &V, b: &V) -> V {
        self.op2("add", a, b)
    }
    pub fn sub(&mut self, a: &V, b: &V) -> V {
        self.op2("subtract", a, b)
    }
    pub fn mul(&mut self, a: &V, b: &V) -> V {
        self.op2("multiply", a, b)
    }
    pub fn div(&mut self, a: &V, b: &V) -> V {
        self.op2("divide", a, b)
    }
    pub fn max(&mut self, a: &V, b: &V) -> V {
        self.op2("maximum", a, b)
    }
    pub fn min(&mut self, a: &V, b: &V) -> V {
        self.op2("minimum", a, b)
    }
    pub fn or(&mut self, a: &V, b: &V) -> V {
        self.op2("or", a, b)
    }
    pub fn and(&mut self, a: &V, b: &V) -> V {
        self.op2("and", a, b)
    }
    pub fn shl(&mut self, a: &V, b: &V) -> V {
        self.op2("shift_left", a, b)
    }
    pub fn shr(&mut self, a: &V, b: &V) -> V {
        self.op2("shift_right_logical", a, b)
    }
    pub fn exp(&mut self, x: &V) -> V {
        self.op1("exponential", x)
    }
    pub fn tanh(&mut self, x: &V) -> V {
        self.op1("tanh", x)
    }
    pub fn sqrt(&mut self, x: &V) -> V {
        self.op1("sqrt", x)
    }
    pub fn neg(&mut self, x: &V) -> V {
        self.op1("negate", x)
    }

    /// `x ∘ c` with a scalar constant broadcast to `x`'s shape.
    pub fn splat_like(&mut self, x: &V, c: f64) -> V {
        self.splat(x.ty, &x.shape.clone(), c)
    }
    pub fn mul_c(&mut self, x: &V, c: f64) -> V {
        let k = self.splat_like(x, c);
        self.mul(x, &k)
    }
    pub fn add_c(&mut self, x: &V, c: f64) -> V {
        let k = self.splat_like(x, c);
        self.add(x, &k)
    }
    pub fn div_c(&mut self, x: &V, c: f64) -> V {
        let k = self.splat_like(x, c);
        self.div(x, &k)
    }

    /// Broadcast a scalar value to `shape`.
    pub fn bscalar(&mut self, s: &V, shape: &[usize]) -> V {
        assert!(s.shape.is_empty());
        self.bcast(s, shape, &[])
    }

    pub fn cmp(&mut self, dir: Cmp, a: &V, b: &V) -> V {
        assert_eq!(a.shape, b.shape);
        let v = self.fresh(Ty::Pred, &a.shape);
        let d = match dir {
            Cmp::Eq => "EQ",
            Cmp::Lt => "LT",
            Cmp::Ge => "GE",
            Cmp::Gt => "GT",
        };
        let (an, bn, at, bt) = (a.name.clone(), b.name.clone(), a.tt(), b.tt());
        let ct = v.tt();
        self.emit(
            &v,
            format_args!("stablehlo.compare {d}, {an}, {bn} : ({at}, {bt}) -> {ct}"),
        );
        v
    }

    pub fn select(&mut self, p: &V, a: &V, b: &V) -> V {
        assert_eq!(a.shape, b.shape);
        let v = self.fresh(a.ty, &a.shape);
        let (pn, an, bn, pt, t) = (
            p.name.clone(),
            a.name.clone(),
            b.name.clone(),
            p.tt(),
            a.tt(),
        );
        self.emit(
            &v,
            format_args!("stablehlo.select {pn}, {an}, {bn} : {pt}, {t}"),
        );
        v
    }

    // ---- reductions / contractions ---------------------------------------------

    fn reduce(&mut self, x: &V, dims: &[usize], op: &str, init: f64) -> V {
        let init = self.scalar(x.ty, init);
        let shape: Vec<usize> = (0..x.shape.len())
            .filter(|d| !dims.contains(d))
            .map(|d| x.shape[d])
            .collect();
        let v = self.fresh(x.ty, &shape);
        let (n, i, a, it, b) = (x.name.clone(), init.name.clone(), x.tt(), init.tt(), v.tt());
        self.emit(
            &v,
            format_args!(
                "stablehlo.reduce({n} init: {i}) applies stablehlo.{op} across dimensions = [{}] : ({a}, {it}) -> {b}",
                list(dims)
            ),
        );
        v
    }

    pub fn sum(&mut self, x: &V, dims: &[usize]) -> V {
        self.reduce(x, dims, "add", 0.0)
    }
    pub fn rmax(&mut self, x: &V, dims: &[usize]) -> V {
        assert!(x.ty.is_float());
        self.reduce(x, dims, "maximum", f64::NEG_INFINITY)
    }

    /// `dot_general` with an f32 result; the operands keep their types.
    pub fn dot(
        &mut self,
        a: &V,
        b: &V,
        batch: (&[usize], &[usize]),
        contract: (&[usize], &[usize]),
        highest: bool,
    ) -> V {
        let mut shape = Vec::new();
        for &d in batch.0 {
            shape.push(a.shape[d]);
        }
        for d in 0..a.shape.len() {
            if !batch.0.contains(&d) && !contract.0.contains(&d) {
                shape.push(a.shape[d]);
            }
        }
        for d in 0..b.shape.len() {
            if !batch.1.contains(&d) && !contract.1.contains(&d) {
                shape.push(b.shape[d]);
            }
        }
        let v = self.fresh(Ty::F32, &shape);
        let bd = if batch.0.is_empty() {
            String::new()
        } else {
            format!(
                "batching_dims = [{}] x [{}], ",
                list(batch.0),
                list(batch.1)
            )
        };
        let p = if highest { "HIGHEST" } else { "DEFAULT" };
        let (an, bn, at, bt, ct) = (a.name.clone(), b.name.clone(), a.tt(), b.tt(), v.tt());
        self.emit(
            &v,
            format_args!(
                "stablehlo.dot_general {an}, {bn}, {bd}contracting_dims = [{}] x [{}], precision = [{p}, {p}] : ({at}, {bt}) -> {ct}",
                list(contract.0),
                list(contract.1)
            ),
        );
        v
    }

    /// N-d convolution, f32 result. `lhs` dims are given by `lhs_spec`
    /// (e.g. `"b, f, 0, 1"`), the kernel is `[o, i, spatial…]`, the result
    /// laid out like the input.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &mut self,
        lhs: &V,
        rhs: &V,
        lhs_spec: &str,
        out_shape: &[usize],
        stride: &[usize],
        pad: &[(usize, usize)],
        highest: bool,
    ) -> V {
        let n = stride.len();
        let rhs_spec = std::iter::once("o".to_string())
            .chain(std::iter::once("i".to_string()))
            .chain((0..n).map(|i| i.to_string()))
            .collect::<Vec<_>>()
            .join(", ");
        let v = self.fresh(Ty::F32, out_shape);
        let pads = pad
            .iter()
            .map(|(a, b)| format!("[{a}, {b}]"))
            .collect::<Vec<_>>()
            .join(", ");
        let ones = list(&vec![1; n]);
        let p = if highest { "HIGHEST" } else { "DEFAULT" };
        let (ln, rn, lt, rt, ot) = (
            lhs.name.clone(),
            rhs.name.clone(),
            lhs.tt(),
            rhs.tt(),
            v.tt(),
        );
        self.emit(
            &v,
            format_args!(
                "stablehlo.convolution({ln}, {rn}) dim_numbers = [{lhs_spec}]x[{rhs_spec}]->[{lhs_spec}], window = {{stride = [{}], pad = [{pads}], lhs_dilate = [{ones}], rhs_dilate = [{ones}]}} {{batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision {p}>, #stablehlo<precision {p}>]}} : ({lt}, {rt}) -> {ot}",
                list(stride)
            ),
        );
        v
    }
}
