# Feature probe: does a Taichi replacement (Quadrants, the Genesis AI fork with LLVM 22) do
# everything starsim needs?  Runs unchanged under Taichi (.venv) and Quadrants (.venv-qd), so
# the two can be compared.  Test only (6 Dec 2026).
#   .venv\Scripts\python tools\t_quadrants.py          (Taichi)
#   .venv-qd\Scripts\python tools\t_quadrants.py       (Quadrants)
#   env STARSIM_ARCH (default cuda), PTX=1 (also dump the generated GPU code of two sums and
#   report its target and whether float64 atomic adds are native)
# Each check prints PASS/FAIL against NumPy; timing of whole-grid sums at the end.
import os, sys, time, tempfile, glob, re
import numpy as np
try:
    import quadrants as ti
    LIB = "quadrants"
except ImportError:
    import taichi as ti
    LIB = "taichi"
ARCH = os.environ.get('STARSIM_ARCH', 'cuda')
PTX = os.environ.get('PTX') == '1'
results = []


def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def run(name, fn):
    try:
        fn()
    except Exception as e:                                   # a missing feature shows here
        check(name, False, f"EXCEPTION {type(e).__name__}: {str(e).splitlines()[0][:200]}")


ptxdir = tempfile.mkdtemp(prefix="qdptx_") if PTX else None
if PTX:
    os.chdir(ptxdir)
kw = dict(device_memory_fraction=0.7) if ARCH == 'cuda' else {}
if PTX:
    kw.update(print_kernel_asm=True, offline_cache=False)
else:
    kw.update(offline_cache=True)
# the options starsim's run.py passes
ti.init(arch=getattr(ti, ARCH), random_seed=0, log_level=ti.ERROR, kernel_profiler=True, **kw)
print(f"library {LIB}, arch {ARCH}", flush=True)
rng = np.random.default_rng(1)
N = 128                                                       # 2,097,152 cells, like a level
a_np = rng.random((N, N, N), dtype=np.float32) + 0.5
af = ti.field(ti.f32, (N, N, N)); af.from_numpy(a_np)
ref_sum = float((a_np.astype(np.float64) ** 2).sum())
ref_max = float(a_np.max())


# 1. float64 atomic sums and atomic max/min (the old code's pattern, ~80 places)
def t_atomics():
    s = ti.field(ti.f64, ()); mx = ti.field(ti.f64, ()); mn = ti.field(ti.f32, ()); ci = ti.field(ti.i32, ())
    loc = ti.field(ti.f64, ())

    @ti.kernel
    def k():
        for I in ti.grouped(af):
            x = ti.cast(af[I], ti.f64)
            s[None] += x * x
            ti.atomic_max(mx[None], x)
            ti.atomic_min(mn[None], af[I])
            ti.atomic_add(ci[None], 1)

    @ti.kernel
    def kloc() -> ti.f64:                                     # kernel-local accumulator -> reduction
        t = ti.cast(0.0, ti.f64)
        for i, j, l in ti.ndrange(N, N, N):
            t += ti.cast(af[i, j, l], ti.f64) ** 2
        return t
    mn[None] = 1e30
    k(); ti.sync()
    check("f64 atomic add", abs(s[None] / ref_sum - 1) < 1e-12, f"rel err {abs(s[None] / ref_sum - 1):.1e}")
    check("f64 atomic max / f32 atomic min / i32 atomic add",
          mx[None] == ref_max and mn[None] == a_np.min() and ci[None] == N ** 3)
    r = kloc()
    check("f64 local accumulator (reduction)", abs(r / ref_sum - 1) < 1e-12, f"rel err {abs(r / ref_sum - 1):.1e}")


# 2. the tree sum of radpack.py (--rad-sums tree): data_oriented class, loop_config(block_dim),
#    simt.block.SharedArray + sync, while loop, ti.static branch
@ti.data_oriented
class Tree:
    TT, TU = 65536, 256

    def __init__(self):
        self.part = ti.field(ti.f64, (self.TT,))
        self.S = ti.field(ti.f64, (4,))

    @ti.func
    def _finish(self, slot, mx: ti.template()):
        ti.loop_config(block_dim=self.TU)
        for u in range(self.TU):
            sh = ti.simt.block.SharedArray((self.TU,), ti.f64)
            a = ti.cast(0.0, ti.f64)
            for k in range(self.TT // self.TU):
                v = self.part[u + k * self.TU]
                if ti.static(mx):
                    a = ti.max(a, v)
                else:
                    a += v
            sh[u] = a
            ti.simt.block.sync()
            st = self.TU // 2
            while st > 0:
                if u < st:
                    if ti.static(mx):
                        sh[u] = ti.max(sh[u], sh[u + st])
                    else:
                        sh[u] = sh[u] + sh[u + st]
                ti.simt.block.sync()
                st //= 2
            if u == 0:
                self.S[slot] = sh[0]

    @ti.kernel
    def run(self, f: ti.template(), mx: ti.template()):
        M = N * N * N
        nk = (M + self.TT - 1) // self.TT
        for t in range(self.TT):
            a = ti.cast(0.0, ti.f64)
            for kk in range(nk):
                i = t + kk * self.TT
                if i < M:
                    x = ti.cast(f[i // (N * N), (i // N) % N, i % N], ti.f64)
                    if ti.static(mx):
                        a = ti.max(a, x)
                    else:
                        a += x * x
            self.part[t] = a
        self._finish(1 if ti.static(mx) else 0, mx)


tree = None


def t_tree():
    global tree
    tree = Tree()
    tree.run(af, False); tree.run(af, True); ti.sync()
    s, m = tree.S[0], tree.S[1]
    check("tree sum (SharedArray, block sync, loop_config)", abs(s / ref_sum - 1) < 1e-12,
          f"rel err {abs(s / ref_sum - 1):.1e}")
    check("tree max", m == ref_max)
    s2 = []
    for _ in range(3):
        tree.run(af, False); ti.sync(); s2.append(tree.S[0])
    check("tree sum bit-reproducible", len(set(s2 + [s])) == 1)


# 3. FieldsBuilder: build, use, destroy, rebuild (radpack's packed arrays)
def t_fb():
    for rep in range(2):
        fb = ti.FieldsBuilder()
        f4 = ti.field(ti.f32); f2 = ti.field(ti.f64); f1 = ti.field(ti.i32)
        fb.dense(ti.ijkl, (3, 8, 8, 8)).place(f4)
        fb.dense(ti.ij, (5, 7)).place(f2)
        fb.dense(ti.i, (11,)).place(f1)
        tr = fb.finalize()

        @ti.kernel
        def fill():
            for I in ti.grouped(f4):
                f4[I] = I[0] + 10 * I[3]
            for I in ti.grouped(f2):
                f2[I] = 0.5 * I[0] * I[1]
            for i in f1:
                f1[i] = i * i
        fill(); ti.sync()
        ok = (f4.to_numpy()[2, 0, 0, 7] == 72 and f2.to_numpy()[4, 6] == 12.0 and f1.to_numpy()[10] == 100)
        tr.destroy()
        check(f"FieldsBuilder ijkl/ij/i, finalize, destroy (round {rep + 1})", bool(ok))


# 4. vectors, matrices, static unrolling, templates, i8/i64, ndarray round trip, fill
def t_types():
    v = ti.Vector.field(3, ti.f32, (64,)); m = ti.Matrix.field(3, 3, ti.f64, (8,))
    b = ti.field(ti.i8, (16,)); q = ti.field(ti.i64, ())
    vec3 = ti.types.vector(3, ti.f64)

    @ti.func
    def norm2(x: ti.template()):
        return x.dot(x)

    @ti.kernel
    def k(sc: ti.f32):
        for i in v:
            w = vec3(i, 2 * i, 3)
            for d in ti.static(range(3)):
                v[i][d] = ti.cast(w[d], ti.f32) * sc
        for j in m:
            mm = ti.Matrix.zero(ti.f64, 3, 3)
            mm[0, 0] = j; mm[1, 2] = ti.sqrt(2.0); mm[2, 1] = ti.exp(1.0)
            m[j] = mm
        for i in b:
            b[i] = ti.cast(i - 8, ti.i8)
        q[None] = ti.cast(1, ti.i64) << 40
    k(2.0); ti.sync()
    vn = v.to_numpy(); mn = m.to_numpy()
    ok = (np.allclose(vn[5], [10, 20, 6]) and mn[7, 0, 0] == 7 and abs(mn[0, 1, 2] - 2 ** .5) < 1e-6
          and b.to_numpy()[0] == -8 and q[None] == 2 ** 40)
    check("Vector/Matrix fields, types.vector, static unroll, i8, i64", bool(ok))

    nd = ti.ndarray(ti.f32, (N, N, N))
    g = ti.field(ti.f32, (N, N, N))

    @ti.kernel
    def f2nd(f: ti.template(), a: ti.types.ndarray(dtype=ti.f32, ndim=3)):
        for i, j, l in f:
            a[i, j, l] = 2 * f[i, j, l]

    @ti.kernel
    def nd2f(a: ti.types.ndarray(dtype=ti.f32, ndim=3), f: ti.template()):
        for i, j, l in f:
            f[i, j, l] = a[i, j, l] + 1
    f2nd(af, nd); nd2f(nd, g); ti.sync()
    check("ndarray + types.ndarray arguments", np.allclose(g.to_numpy(), 2 * a_np + 1))
    g.fill(3.5)
    check("field.fill / to_numpy", bool((g.to_numpy() == 3.5).all()))
    # cupy interop: starsim moves ndarrays to cupy for the gravity FFTs via to_numpy; check it is there
    try:
        import cupy as cp
        c = cp.asarray(nd.to_numpy())
        check("ndarray -> cupy", abs(float(c.sum()) - 2 * float(a_np.sum())) < 1e-3 * float(a_np.sum()))
    except ImportError:
        print("     (cupy not installed: skipped)")


# 5. random numbers: statistics only (different generators cannot be bit-identical)
def t_random():
    M = 1 << 21
    u = ti.field(ti.f32, (M,)); r = ti.field(ti.f32, (M,))

    @ti.kernel
    def k():
        for i in u:
            u[i] = ti.random(ti.f32)
            r[i] = ti.randn(ti.f32)
    k(); ti.sync()
    un, rn = u.to_numpy(), r.to_numpy()
    tol = 5 / np.sqrt(M)
    ok = (abs(un.mean() - 0.5) < tol and un.min() >= 0 and un.max() < 1 and abs(rn.mean()) < 2 * tol
          and abs(rn.std() - 1) < 3 * tol)
    check("ti.random / ti.randn statistics", bool(ok),
          f"uniform mean {un.mean():.4f}, normal mean {rn.mean():+.4f} std {rn.std():.4f}")


# 6. math functions (f32 and f64) against NumPy
def t_math():
    x = np.linspace(0.1, 3.0, 1000)
    xf = ti.field(ti.f64, (1000,)); y = ti.field(ti.f64, (1000, 8)); y32 = ti.field(ti.f32, (1000, 2))
    xf.from_numpy(x)

    @ti.kernel
    def k():
        for i in xf:
            t = xf[i]
            y[i, 0] = ti.sqrt(t); y[i, 1] = ti.log(t); y[i, 2] = ti.exp(t); y[i, 3] = ti.pow(t, 1.7)
            y[i, 4] = ti.floor(3 * t); y[i, 5] = ti.abs(t - 1.5); y[i, 6] = ti.sin(t); y[i, 7] = ti.cos(t)
            y32[i, 0] = ti.exp(ti.cast(t, ti.f32)); y32[i, 1] = ti.log(ti.cast(t, ti.f32))
    k(); ti.sync()
    ref = np.stack([np.sqrt(x), np.log(x), np.exp(x), x ** 1.7, np.floor(3 * x), abs(x - 1.5), np.sin(x), np.cos(x)], 1)
    # absolute error for log/sin/cos (they pass through 0), relative for the rest
    yn = y.to_numpy()
    scale = np.maximum(np.abs(ref), 1.0)
    per = np.max(np.abs(yn - ref) / scale, 0)
    e64 = float(per.max())
    r32 = np.stack([np.exp(x), np.log(x)], 1)
    e32 = float(np.max(np.abs(y32.to_numpy() - r32) / np.maximum(np.abs(r32), 1.0)))
    names = "sqrt log exp pow floor abs sin cos".split()
    # Taichi's CUDA default (fast_math) gives ~1e-7 in some f64 functions: the yardstick is "no worse
    # than Taichi", so the per-function errors are printed for comparison
    check("math in f64 (sqrt log exp pow floor abs sin cos)", e64 < 1e-6,
          "max err " + " ".join(f"{n} {e:.0e}" for n, e in zip(names, per)))
    check("math in f32 (exp log)", e32 < 1e-5, f"max err {e32:.1e}")


# 7. profiler (used by --profile tools)
def t_prof():
    ti.profiler.clear_kernel_profiler_info()
    tree.run(af, False); ti.sync()
    tt = ti.profiler.get_kernel_profiler_total_time()
    check("kernel profiler total time", tt > 0, f"{1e3 * tt:.2f} ms")


for name, fn in [("atomics", t_atomics), ("tree", t_tree), ("FieldsBuilder", t_fb), ("types", t_types),
                 ("random", t_random), ("math", t_math), ("profiler", t_prof)]:
    run(name, fn)


# 8. speed of whole-grid sums (ms per call; compare between the two libraries)
def timeit(f, n=20):
    f(); ti.sync(); t0 = time.perf_counter()
    for _ in range(n):
        f()
    ti.sync(); return 1e3 * (time.perf_counter() - t0) / n


try:
    bf = ti.field(ti.f32, (N, N, N)); s64 = ti.field(ti.f64, ()); s32 = ti.field(ti.f32, ())

    @ti.kernel
    def kcopy():
        for I in ti.grouped(af):
            bf[I] = af[I] * af[I]

    @ti.kernel
    def kat64():
        for I in ti.grouped(af):
            s64[None] += ti.cast(af[I], ti.f64) ** 2

    @ti.kernel
    def kat32():
        for I in ti.grouped(af):
            s32[None] += af[I] * af[I]
    print(f"\ntiming (ms per call, 2M cells): copy {timeit(kcopy):.3f}  f64 atomic sum {timeit(kat64):.3f}  "
          f"f32 atomic sum {timeit(kat32):.3f}  tree sum {timeit(lambda: tree.run(af, False)):.3f}", flush=True)
except Exception as e:
    print("timing failed:", e)

if PTX:
    ti.sync()
    files = sorted(glob.glob(os.path.join(ptxdir, "*.ptx")) + glob.glob(os.path.join(ptxdir, "**", "*.ptx"), recursive=True))
    print(f"\nPTX files written: {len(files)} in {ptxdir}")
    tg = set(); n64 = ncas = 0
    for p in files:
        s = open(p, errors="ignore").read()
        tg.update(re.findall(r"\.target\s+(\w+)", s))
        if re.search(r"atom\.(global\.|shared\.)?add\.f64", s): n64 += 1
        if "atom.global.cas.b64" in s or "atom.cas.b64" in s: ncas += 1
    print(f"targets {sorted(tg)}; files with native atom.add.f64: {n64}; with 64-bit compare-and-swap: {ncas}")

nf = sum(1 for _, ok in results if not ok)
print(f"\nSUMMARY {LIB}: {len(results) - nf} PASS, {nf} FAIL")
