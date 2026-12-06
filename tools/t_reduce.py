# How fast a whole-grid sum is on this GPU, for each way of writing it in Taichi (test only).
#   python tools/t_reduce.py            (STARSIM_ARCH default cuda; ~1 min)
# Found on a rented RTX 5090 (5 Dec): the packed radiation CG's sum kernels (dot_pAp, update,
# resid_precond, rel) took ~1.3 ms per call on a 2M-cell grid while a plain matrix-vector kernel
# took 0.013 ms - as if every cell added to one memory word in turn (no per-block reduction).
# Each pattern below sums x*x over L x N^3 cells (as the solver: f32 data, f64 sum) and is
# timed against a plain copy kernel of the same size.  PASS per pattern: sum correct to 1e-6.
# A pattern is "slow" if it takes more than 10x the copy kernel.  "tree": the atomic-free
# float64 sum and max of --rad-sums tree (3 passes, no atomics; sum order fixed).
import os as _o
import time
import numpy as np
import taichi as ti

ARCH = _o.environ.get('STARSIM_ARCH', 'cuda')
ti.init(arch=getattr(ti, ARCH), offline_cache=False)
L, N = 8, 64
x = ti.field(ti.f32, (L, N, N, N))
y = ti.field(ti.f32, (L, N, N, N))
S = ti.field(ti.f64, 16)
s0 = ti.field(ti.f64, ())
s0f = ti.field(ti.f32, ())
rng = np.random.default_rng(1)
x.from_numpy(rng.random((L, N, N, N), dtype=np.float32))


@ti.kernel
def copy(nl: ti.i32):
    for j, i0, i1, i2 in ti.ndrange(nl, N, N, N):
        y[j, i0, i1, i2] = x[j, i0, i1, i2] * 2.0


@ti.kernel
def local_store(nl: ti.i32):                       # as the solver: local f64 sum, one store
    s = ti.cast(0.0, ti.f64)
    for j, i0, i1, i2 in ti.ndrange(nl, N, N, N):
        s += ti.cast(x[j, i0, i1, i2], ti.f64) * ti.cast(x[j, i0, i1, i2], ti.f64)
    S[1] = s


@ti.kernel
def atomic_0d(nl: ti.i32):                         # as --rad-fused: f64 0-D field
    for j, i0, i1, i2 in ti.ndrange(nl, N, N, N):
        s0[None] += ti.cast(x[j, i0, i1, i2], ti.f64) * ti.cast(x[j, i0, i1, i2], ti.f64)


@ti.kernel
def atomic_elem(nl: ti.i32):                       # f64 array element
    for j, i0, i1, i2 in ti.ndrange(nl, N, N, N):
        S[1] += ti.cast(x[j, i0, i1, i2], ti.f64) * ti.cast(x[j, i0, i1, i2], ti.f64)


@ti.kernel
def atomic_0d_f32(nl: ti.i32):                     # f32 0-D field (less accurate; speed only)
    for j, i0, i1, i2 in ti.ndrange(nl, N, N, N):
        s0f[None] += x[j, i0, i1, i2] * x[j, i0, i1, i2]


@ti.kernel
def local_store_f32(nl: ti.i32):                   # f32 local sum (speed only)
    s = 0.0
    for j, i0, i1, i2 in ti.ndrange(nl, N, N, N):
        s += x[j, i0, i1, i2] * x[j, i0, i1, i2]
    S[2] = s


@ti.kernel
def two_stage(nl: ti.i32):                         # f32 partial sums per 64-cell row, then f64
    for j, i0, i1 in ti.ndrange(nl, N, N):
        p = 0.0
        for i2 in range(N):
            v = x[j, i0, i1, i2]
            p += v * v
        y[j, i0, i1, 0] = p
    s = ti.cast(0.0, ti.f64)
    for j, i0, i1 in ti.ndrange(nl, N, N):
        s += ti.cast(y[j, i0, i1, 0], ti.f64)
    S[3] = s


TT, TU = 65536, 256                               # tree: threads of pass 1, of pass 2
part = ti.field(ti.f64, TT)
part2 = ti.field(ti.f64, TU)


@ti.func
def _tree_finish(slot, mx: ti.template()):
    for u in range(TU):                            # pass 2: 256 threads, coalesced
        a = ti.cast(0.0, ti.f64)
        for k in range(TT // TU):
            v = part[u + k * TU]
            if ti.static(mx):
                a = ti.max(a, v)
            else:
                a += v
        part2[u] = a
    for _ in range(1):                             # pass 3: one thread
        a = ti.cast(0.0, ti.f64)
        for k in range(TU):
            if ti.static(mx):
                a = ti.max(a, part2[k])
            else:
                a += part2[k]
        S[slot] = a


@ti.func
def _tree_finish1(slot, mx: ti.template()):
    # passes 2+3 in one task: one block of TU threads, shared-memory tree (no atomics)
    ti.loop_config(block_dim=TU)
    for u in range(TU):
        sh = ti.simt.block.SharedArray((TU,), ti.f64)
        a = ti.cast(0.0, ti.f64)
        for k in range(TT // TU):
            v = part[u + k * TU]
            if ti.static(mx):
                a = ti.max(a, v)
            else:
                a += v
        sh[u] = a
        ti.simt.block.sync()
        st = TU // 2
        while st > 0:
            if u < st:
                if ti.static(mx):
                    sh[u] = ti.max(sh[u], sh[u + st])
                else:
                    sh[u] = sh[u] + sh[u + st]         # not +=: that would be an atomic add
            ti.simt.block.sync()
            st //= 2
        if u == 0:
            S[slot] = sh[0]


@ti.kernel
def tree_sum1(nl: ti.i32):                         # as tree_sum, passes 2+3 in one task
    M = nl * N * N * N
    nk = (M + TT - 1) // TT
    for t in range(TT):
        a = ti.cast(0.0, ti.f64)
        for k in range(nk):
            i = t + k * TT
            if i < M:
                v = x[i // (N * N * N), (i // (N * N)) % N, (i // N) % N, i % N]
                a += ti.cast(v, ti.f64) * ti.cast(v, ti.f64)
        part[t] = a
    _tree_finish1(7, False)


@ti.kernel
def tree_max1(nl: ti.i32):
    M = nl * N * N * N
    nk = (M + TT - 1) // TT
    for t in range(TT):
        a = ti.cast(0.0, ti.f64)
        for k in range(nk):
            i = t + k * TT
            if i < M:
                v = x[i // (N * N * N), (i // (N * N)) % N, (i // N) % N, i % N]
                a = ti.max(a, ti.cast(v, ti.f64) * ti.cast(v, ti.f64))
        part[t] = a
    _tree_finish1(8, True)


@ti.kernel
def tree_sum(nl: ti.i32):                          # atomic-free f64 sum (--rad-sums tree)
    M = nl * N * N * N
    nk = (M + TT - 1) // TT
    for t in range(TT):                            # pass 1: thread t takes cells t, t+TT, ...
        a = ti.cast(0.0, ti.f64)
        for k in range(nk):
            i = t + k * TT
            if i < M:
                v = x[i // (N * N * N), (i // (N * N)) % N, (i // N) % N, i % N]
                a += ti.cast(v, ti.f64) * ti.cast(v, ti.f64)
        part[t] = a
    _tree_finish(4, False)


@ti.kernel
def tree_max(nl: ti.i32):                          # atomic-free f64 max
    M = nl * N * N * N
    nk = (M + TT - 1) // TT
    for t in range(TT):
        a = ti.cast(0.0, ti.f64)
        for k in range(nk):
            i = t + k * TT
            if i < M:
                v = x[i // (N * N * N), (i // (N * N)) % N, (i // N) % N, i % N]
                a = ti.max(a, ti.cast(v, ti.f64) * ti.cast(v, ti.f64))
        part[t] = a
    _tree_finish(5, True)


@ti.kernel
def atomic_max64(nl: ti.i32):                      # as the solver's rel(): f64 atomic max
    m = ti.cast(0.0, ti.f64)
    for j, i0, i1, i2 in ti.ndrange(nl, N, N, N):
        v = x[j, i0, i1, i2]
        ti.atomic_max(m, ti.cast(v, ti.f64) * ti.cast(v, ti.f64))
    S[6] = m


ref = float((x.to_numpy().astype(np.float64) ** 2).sum())
refmax = float((x.to_numpy().astype(np.float64) ** 2).max())


def bench(f, get, reset, n=50):
    reset(); f(L); ti.sync()                       # compile
    reset(); ti.sync()
    t0 = time.perf_counter()
    for _ in range(n):
        f(L)
    ti.sync()
    t = (time.perf_counter() - t0) / n
    v = get()
    return t, v


def z():
    S.fill(0); s0[None] = 0; s0f[None] = 0


print(f"arch {ARCH}, grid {L} x {N}^3 = {L * N ** 3} cells, Taichi {ti.__version__}")
tc, _ = bench(copy, lambda: 0.0, z)
print(f"{'copy (no sum)':28s} {1e3 * tc:8.3f} ms/call")
rows = [("local f64 + store (solver)", local_store, lambda: S[1], True),
        ("atomic f64 0-D (--rad-fused)", atomic_0d, lambda: s0[None] / 50, False),
        ("atomic f64 array element", atomic_elem, lambda: S[1] / 50, False),
        ("two-stage rows (f32) + f64", two_stage, lambda: S[3], True),
        ("atomic f32 0-D", atomic_0d_f32, lambda: s0f[None] / 50, False),
        ("local f32 + store", local_store_f32, lambda: S[2], True),
        ("tree f64, no atomics (new)", tree_sum, lambda: S[4], True),
        ("max: atomic f64 (solver rel)", atomic_max64, lambda: S[6], True),
        ("max: tree f64 (new)", tree_max, lambda: S[5], True),
        ("tree, 2 tasks (shared mem)", tree_sum1, lambda: S[7], True),
        ("max: tree, 2 tasks", tree_max1, lambda: S[8], True)]
for name, f, get, _ in rows:
    t, v = bench(f, get, z)                        # atomic patterns: 50 calls accumulated
    r0 = refmax if name.startswith('max') else ref
    err = abs(v - r0) / r0
    tol = 1e-6 if 'f32' not in name or 'two-stage' in name else 1e-3
    ok = err < tol
    print(f"{name:28s} {1e3 * t:8.3f} ms/call  {t / tc:6.1f}x copy  sum error {err:.1e} "
          f"{'PASS' if ok else 'FAIL'}{'  SLOW' if t > 10 * tc else ''}")
