"""Packed composite radiation solver: all optically thick levels in one set of arrays.

The default solver (Hierarchy._composite_solve) launches one GPU kernel per level
for every operation of every CG iteration and waits for a number per level and
dot product: on a GTX 1050 under Windows that is ~44 launches (0.13 ms each) and
18 waits (~1.2 ms each) per iteration, ~90% of the radiation time.  Here every
operation is one kernel over all levels (the levels' unknowns are copied into
arrays of shape (levels, N, N, N) at the start of a solve), the CG scalars stay
on the device in double precision, reductions use kernel-local accumulators, and
the host reads one number every `check` iterations.

The equations are exactly those of the default solver (see grid.Mesh.c_matvec /
c_interface): volume form in units of the top thick level's cell, intra-level
face coefficients kD D_face s, vacuum faces kvac s^2 on the top level, and a
symmetric coupling kD D s_f^2 / ((s_f + s_c)/2) between a fine edge cell and the
coarse cell beside it.
"""
import numpy as np
import taichi as ti


@ti.data_oriented
class PackedSolver:
    def __init__(self, N, L, fp):
        """arrays for L levels, in their own SNode tree so that release() can free them
        (Hierarchy sizes L to the thick levels plus a little room and rebuilds when
        more levels become thick; until 3 Dec it allocated all max_levels, ~290 MB
        for 20 levels at N = 64, and the next refinement level then failed to allocate)"""
        self.N, self.L = N, L
        sh = (L, N, N, N)
        fb = ti.FieldsBuilder()

        def f(dt=fp, n=0, shape=sh):                 # one dense block per field (layout as before)
            a = ti.field(dt) if n == 0 else ti.Vector.field(n, dt)
            fb.dense(ti.ijkl if len(shape) == 4 else ti.i, shape).place(a)
            return a
        self.x, self.r, self.z, self.p, self.Ap = f(), f(), f(), f(), f()
        self.rhs, self.a, self.diag = f(), f(), f()
        self.k = f(fp, 6)                            # face coefficients (-x,+x,-y,+y,-z,+z)
        self.mask = f(ti.i8)                         # 1: unknown (uncovered cell of a thick level)
        nif = L * 6 * N * N
        self.if_c = f(ti.i32, 4, (nif,))             # (level, i, j, k) of the fine edge cell
        self.if_p = f(ti.i32, 4, (nif,))             # (level, i, j, k) of the coarse cell beside it
        self.if_k = f(fp, 0, (nif,))
        self.nif = ti.field(ti.i32)
        fb.place(self.nif)
        self.S = f(ti.f64, 0, (8,))                  # 0 rz, 1 pAp, 2 rz_new, 3 max rel. residual
        self._tree = fb.finalize()

    def release(self):
        """free the arrays (the instance is unusable afterwards).  Taichi recompiles
        every kernel after a tree is destroyed (from the offline cache, i.e. the source
        on disk is read again: do not edit starsim/ while a run is going)"""
        if self._tree is not None:
            self._tree.destroy(); self._tree = None

    # ---------------------------------------------------------------- packing
    @ti.kernel
    def pack(self, j: ti.i32, l: ti.template(), dt_s: ti.f32, s: ti.f32, top: ti.i32,
             kD: ti.f32, kvac: ti.f32, init_x: ti.i32):
        N = self.N
        for I in ti.grouped(l.E):
            J4 = ti.Vector([j, I[0], I[1], I[2]])
            if l.covered[I] == 0:
                self.mask[J4] = 1
                rho = ti.max(l.rho[I], 0.0)
                a = s * s * s * (1.0 + dt_s * l.fleck[I] * 2.99792458e10 * rho * l.kP[I])
                kk = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                for d in ti.static(range(3)):
                    for t in ti.static(range(2)):
                        Jn = I; Jn[d] = I[d] + (2 * t - 1)
                        if 0 <= Jn[d] < N:
                            if l.covered[Jn] == 0:
                                kk[2 * d + t] = kD * l.Dface(I, Jn) * s
                        elif top == 1:
                            a += kvac * s * s
                self.a[J4] = a
                self.k[J4] = kk
                self.rhs[J4] = l.rhs[I]
                if init_x == 1:
                    self.x[J4] = l.E[I]
            else:
                self.mask[J4] = 0
                self.a[J4] = 1.0
                self.k[J4] = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                self.rhs[J4] = 0.0
                self.x[J4] = 0.0

    @ti.kernel
    def pack_interface(self, j: ti.i32, l: ti.template(), p: ti.template(), lop: ti.types.vector(3, ti.f32),
                       s: ti.f32, sp: ti.f32, kD: ti.f32):
        """couplings between level j's edge cells and the level j-1 cells beside them"""
        N = self.N
        for I in ti.grouped(l.E):
            if l.covered[I] == 0:
                for d in ti.static(range(3)):
                    for t in ti.static(range(2)):
                        Jn = I; Jn[d] = I[d] + (2 * t - 1)
                        if not (0 <= Jn[d] < N):
                            xg = l.lo_f[None] + (ti.cast(Jn, ti.f32) + 0.5) * l.dx
                            C = ti.cast(ti.floor((xg - lop) / p.dx), ti.i32)
                            if 0 <= C[0] < N and 0 <= C[1] < N and 0 <= C[2] < N:
                                D = 2.0 / (1.0 / ti.max(l.Dc[I], 1e-30) + 1.0 / ti.max(p.Dc[C], 1e-30))
                                q = ti.atomic_add(self.nif[None], 1)
                                self.if_c[q] = ti.Vector([j, I[0], I[1], I[2]])
                                self.if_p[q] = ti.Vector([j - 1, C[0], C[1], C[2]])
                                self.if_k[q] = kD * D * s * s / (0.5 * (s + sp))

    @ti.kernel
    def unpack(self, j: ti.i32, l: ti.template()):
        for I in ti.grouped(l.cg_x):
            l.cg_x[I] = self.x[j, I[0], I[1], I[2]] if l.covered[I] == 0 else 0.0

    # ---------------------------------------------------------------- operator
    @ti.kernel
    def make_diag(self, nl: ti.i32):
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            kk = self.k[J4]
            self.diag[J4] = self.a[J4] + kk.sum() if self.mask[J4] == 1 else 1.0
        for q in range(self.nif[None]):
            ti.atomic_add(self.diag[self.if_c[q]], self.if_k[q])
            ti.atomic_add(self.diag[self.if_p[q]], self.if_k[q])

    @ti.func
    def _nb(self, src: ti.template(), J4, d, t):
        Jn = J4
        Jn[1 + d] = J4[1 + d] + (2 * t - 1)
        Jn[1 + d] = ti.min(ti.max(Jn[1 + d], 0), self.N - 1)     # coefficient is 0 there anyway
        return src[Jn]

    @ti.kernel
    def matvec(self, src: ti.template(), dst: ti.template(), nl: ti.i32):
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            if self.mask[J4] == 1:
                xi = src[J4]
                v = self.a[J4] * xi
                kk = self.k[J4]
                for d in ti.static(range(3)):
                    for t in ti.static(range(2)):
                        if kk[2 * d + t] != 0:
                            v += kk[2 * d + t] * (xi - self._nb(src, J4, d, t))
                dst[J4] = v
            else:
                dst[J4] = src[J4]
        for q in range(self.nif[None]):
            c4 = self.if_c[q]; p4 = self.if_p[q]; kq = self.if_k[q]
            dlt = src[c4] - src[p4]
            ti.atomic_add(dst[c4], kq * dlt)
            ti.atomic_add(dst[p4], -kq * dlt)

    # ---------------------------------------------------------------- CG pieces
    @ti.kernel
    def resid_precond(self, nl: ti.i32, restart: ti.i32):
        """r = rhs - Ap (Ap holds A x), z = r/diag, S[0] = r.z, S[1..3] = 0; p = z on restart"""
        s = ti.cast(0.0, ti.f64)
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            r = self.rhs[J4] - self.Ap[J4] if self.mask[J4] == 1 else 0.0
            self.r[J4] = r
            z = r / self.diag[J4]
            self.z[J4] = z
            if restart == 1:
                self.p[J4] = z
            s += ti.cast(r, ti.f64) * ti.cast(z, ti.f64)
        self.S[0] = s
        self.S[1] = 0.0; self.S[2] = 0.0; self.S[3] = 0.0

    @ti.kernel
    def dot_pAp(self, nl: ti.i32):
        s = ti.cast(0.0, ti.f64)
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            s += ti.cast(self.p[J4], ti.f64) * ti.cast(self.Ap[J4], ti.f64)
        self.S[1] = s

    @ti.kernel
    def update(self, nl: ti.i32):
        alpha = ti.cast(0.0, ti.f64)
        if self.S[1] > 0:
            alpha = self.S[0] / self.S[1]
        s = ti.cast(0.0, ti.f64)
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            self.x[J4] += ti.cast(alpha * ti.cast(self.p[J4], ti.f64), self.x.dtype)
            r = self.r[J4] - ti.cast(alpha * ti.cast(self.Ap[J4], ti.f64), self.r.dtype)
            self.r[J4] = r
            z = r / self.diag[J4]
            self.z[J4] = z
            s += ti.cast(r, ti.f64) * ti.cast(z, ti.f64)
        self.S[2] = s

    @ti.kernel
    def newdir(self, nl: ti.i32):
        beta = ti.cast(0.0, ti.f64)
        if self.S[0] > 0:
            beta = self.S[2] / self.S[0]
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            self.p[J4] = self.z[J4] + ti.cast(beta * ti.cast(self.p[J4], ti.f64), self.p.dtype)
        self.S[0] = self.S[2]

    @ti.kernel
    def rel(self, nl: ti.i32, Ef: ti.f32):
        m = ti.cast(0.0, ti.f64)
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            d = self.diag[J4] * ti.max(ti.abs(self.x[J4]), Ef)
            ti.atomic_max(m, ti.cast(ti.abs(self.r[J4]) / ti.max(d, 1e-37), ti.f64))
        self.S[3] = m

    # ---------------------------------------------------------------- driver
    def solve(self, H, levs, dts, maxit=2000, check=8):
        """Same contract as Hierarchy._composite_solve: returns the iteration count,
        or None if the solve produced non-finite values twice."""
        from .constants import c
        nl = len(levs)
        ref = levs[0].dx_cm
        sc = [l.dx_cm / ref for l in levs]
        kD = dts / ref ** 2
        kvac = dts * 0.5 * c / ref
        newton = levs[0].newton
        rtol = levs[0].rtol
        Ef = levs[0].Efloor()
        lops = [ti.Vector(l.lo_np.astype(np.float32).tolist()) for l in levs]
        total = 0
        for npass in range(newton + 1):
            for j, l in enumerate(levs):
                l.fld_setup(dts, npass)
                l.c_rhs(sc[j], 1 if j == 0 else 0, kvac)
            for j, l in enumerate(levs):
                self.pack(j, l, dts, sc[j], 1 if j == 0 else 0, kD, kvac, 1 if npass == 0 else 0)
            self.nif[None] = 0
            for j in range(1, nl):
                self.pack_interface(j, levs[j], levs[j - 1], lops[j - 1], sc[j], sc[j - 1], kD)
            self.make_diag(nl)
            self.matvec(self.x, self.Ap, nl)
            self.resid_precond(nl, 1)
            self.rel(nl, Ef)
            r = float(self.S[3])
            it = 0
            fails = 0
            while it < maxit and not (r <= rtol):
                if not np.isfinite(r):
                    fails += 1
                    if fails > 1:
                        return None
                    for j, l in enumerate(levs):
                        self.pack(j, l, dts, sc[j], 1 if j == 0 else 0, kD, kvac, 1)
                    self.matvec(self.x, self.Ap, nl)
                    self.resid_precond(nl, 1)
                    self.rel(nl, Ef); r = float(self.S[3])
                    continue
                for _ in range(check):
                    self.matvec(self.p, self.Ap, nl)
                    self.dot_pAp(nl)
                    self.update(nl)
                    self.newdir(nl)
                    it += 1
                rz_rec = float(self.S[0])
                # residual replacement; restart the directions if the recursive residual drifted
                self.matvec(self.x, self.Ap, nl)
                self.resid_precond(nl, 0)
                rz_t = float(self.S[0])
                if not np.isfinite(rz_t) or abs(rz_t - rz_rec) > 1e-3 * abs(rz_t):
                    self.resid_precond(nl, 1)
                self.rel(nl, Ef)
                r = float(self.S[3])
            total += it
            for j, l in enumerate(levs):
                self.unpack(j, l)
            if npass < newton:
                for l in levs:
                    l.newton_update(dts)
        for l in levs:
            l.c_store()
        return total
