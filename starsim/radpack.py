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
    TT, TU = 65536, 256                              # --rad-sums tree: threads of passes 1 and 2

    def __init__(self, N, L, fp, fused=False, precond="jacobi", mg_sweeps=1, mg_coarse=8, mg_omega=0.8,
                 sums="atomic", vec_fp=None, lean=False):
        """vec_fp: precision of the CG vectors x, r, z, p, Ap (default fp).  --rad-cg64 (opt-in,
        8 Dec): float64 vectors with float32 operator coefficients - the float32 CG loses its
        conjugacy to round-off (4x more iterations, NEXT_STEPS "Speed: the radiation CG ...");
        a symmetric operator stored in float32 is still exact, so the float64 recurrences keep
        CG's convergence at a fraction of --rad-fp64's memory.  Not with mg (asserted).
        lean: --rad-lean on (opt-in, 8 Dec), used only where the interface terms are gathered
        (gather_if) with the Jacobi preconditioner and without fused: p.Ap summed inside the
        matvec (matvec_dot_t; dot_pAp_t and its re-reading of p and Ap dropped), z not stored by
        update_t (newdir_lean forms r/diag itself), and the interface loops over a fixed range
        (no one-thread task for a runtime bound).  Ap, p, x, r as without it; only the p.Ap
        sum is added in another order (round-off).
        fused: CG with two kernels per iteration (opt-in, 5 Dec; see solve()).
        precond: "jacobi" (diagonal, the original) or "mg" (opt-in, 5 Dec: a multigrid
        V-cycle per level, see _mg_apply).
        sums: "atomic" (the original: kernel-local float64 accumulators, which Taichi turns
        into float64 atomic adds) or "tree" (opt-in, 6 Dec: the sums and the maximum of
        resid_precond, dot_pAp, update and rel in three passes without atomics, in a fixed
        order; see _tree_finish).  Float64 atomics are slow on RTX 3090 (~0.6 ms per sum)
        and emulated on GPUs newer than Taichi 1.7.4 knows (RTX 40xx/50xx, ~1.3 ms).
        arrays for L levels, in their own SNode tree so that release() can free them
        (Hierarchy sizes L to the thick levels plus a little room and rebuilds when
        more levels become thick; until 3 Dec it allocated all max_levels, ~290 MB
        for 20 levels at N = 64, and the next refinement level then failed to allocate)"""
        self.N, self.L = N, L
        self.fused, self.precond = bool(fused), precond
        assert sums in ("atomic", "tree"), sums
        self.sums = sums
        self.vfp = vec_fp if vec_fp is not None else fp
        assert self.vfp == fp or precond != "mg", "float64 CG vectors are not implemented for the mg preconditioner"
        # interface terms gathered per cell (no atomic adds) where scattering them would compile
        # to float64 atomics: tree sums with float64 fields (--rad-fp64).  Float32 keeps the
        # original scatter (float32 atomics; tested 8 Dec: the gather makes the tree solve
        # bit-reproducible but each float32 iteration 5% slower on the 1050)
        self.gather_if = sums == "tree" and (fp == ti.f64 or self.vfp == ti.f64)
        self.lean_req = bool(lean)
        self.lean = bool(lean) and self.gather_if and precond == "jacobi" and not fused
        assert precond != "poly" or (sums == "tree" and not fused), "--rad-precond poly needs --rad-sums tree, not --rad-fused"
        self.poly_c = 1.0                            # --rad-precond poly: s(l) = 2 - l / c (set by the caller)
        self.mg_sweeps, self.mg_coarse, self.mg_omega = int(mg_sweeps), int(mg_coarse), float(mg_omega)
        sh = (L, N, N, N)
        fb = ti.FieldsBuilder()

        def f(dt=fp, n=0, shape=sh):                 # one dense block per field (layout as before)
            a = ti.field(dt) if n == 0 else ti.Vector.field(n, dt)
            fb.dense({4: ti.ijkl, 2: ti.ij, 1: ti.i}[len(shape)], shape).place(a)
            return a
        vf = self.vfp
        self.x, self.r, self.z, self.p, self.Ap = f(vf), f(vf), f(vf), f(vf), f(vf)
        self.rhs, self.a, self.diag = f(), f(), f()
        self.k = f(fp, 6)                            # face coefficients (-x,+x,-y,+y,-z,+z)
        self.mask = f(ti.i8)                         # 1: unknown (uncovered cell of a thick level)
        nif = L * 6 * N * N
        self.if_c = f(ti.i32, 4, (nif,))             # (level, i, j, k) of the fine edge cell
        self.if_p = f(ti.i32, 4, (nif,))             # (level, i, j, k) of the coarse cell beside it
        self.if_k = f(fp, 0, (nif,))
        self.nif = ti.field(ti.i32)
        fb.place(self.nif)
        if self.gather_if:
            # interface terms without atomic adds (8 Dec): the list grouped by fine cell (oc: entry
            # order, sc: group starts) and by coarse cell (op, sp), sorted on the host (_seg_build)
            self.if_oc, self.if_op = f(ti.i32, 0, (nif,)), f(ti.i32, 0, (nif,))
            self.if_sc, self.if_sp = f(ti.i32, 0, (nif + 1,)), f(ti.i32, 0, (nif + 1,))
            self.nsc, self.nsp = ti.field(ti.i32), ti.field(ti.i32)
            fb.place(self.nsc, self.nsp)
        self.NIFC = nif
        if self.lean:
            # per interface group: its part of p.Ap (fine-cell groups, coarse-cell groups)
            self.ifs_c, self.ifs_p = f(ti.f64, 0, (nif,)), f(ti.f64, 0, (nif,))
        self.S = f(ti.f64, 0, (8,))                  # 0 rz, 1 pAp, 2 rz_new, 3 max rel. residual
        if sums == "tree":
            self.part = f(ti.f64, 0, (self.TT,))     # pass-1 partial sums (one per thread)
        if self.fused:
            self.p2 = f(self.vfp)                    # second direction buffer (old p -> new p)
            # fused CG scalars as 0-D fields: Taichi reduces atomic sums into a 0-D field per
            # thread block, but not sums into an element of an array (8x slower on the 1050)
            self.fR, self.fRn, self.fP, self.fbeta, self.falpha = [ti.field(ti.f64) for _ in range(5)]
            for q in (self.fR, self.fRn, self.fP, self.fbeta, self.falpha):
                fb.place(q)
        if precond == "poly":
            self.y = f(vf)                           # D^-1 r, read with its neighbours by poly_t
        if precond == "mg":
            self.zt = f()                            # second buffer of the fine-grid smoother
            # coarse grids N/2, N/4, ... 4 of every level, flat: grid g at offset co[g]
            self.cn, self.co = [], []
            n, off = N // 2, 0
            while n >= 4 and N % (2 * n) == 0:
                self.cn.append(n); self.co.append(off); off += n ** 3
                n //= 2
            assert self.cn, "multigrid preconditioner needs N >= 8"
            ct = (L, off)
            self.ca, self.cwx, self.cwy, self.cwz = f(fp, 0, ct), f(fp, 0, ct), f(fp, 0, ct), f(fp, 0, ct)
            self.cx, self.cx2, self.cb = f(fp, 0, ct), f(fp, 0, ct), f(fp, 0, ct)
        self._tree = fb.finalize()
        # --rad-extrap (opt-in, 8 Dec): previous solution per packed level, made on first use
        self.on_check = None                         # test hook: f(npass, iterations, max rel. residual, nl)
        self.hist = None; self._htree = None; self.hkeys = [None] * L; self.hdt = None

    def release(self):
        """free the arrays (the instance is unusable afterwards).  Taichi recompiles
        every kernel after a tree is destroyed (from the offline cache, i.e. the source
        on disk is read again: do not edit starsim/ while a run is going)"""
        if self._tree is not None:
            self._tree.destroy(); self._tree = None
        if self._htree is not None:
            self._htree.destroy(); self._htree = None

    # ---------------------------------------------------------------- start guess (--rad-extrap)
    def _ensure_hist(self):
        if self.hist is None:
            fb = ti.FieldsBuilder()
            self.hist = ti.field(ti.f32)
            fb.dense(ti.ijkl, (self.L, self.N, self.N, self.N)).place(self.hist)
            self.hg = ti.field(ti.f32)
            fb.dense(ti.i, (self.L,)).place(self.hg)
            self._htree = fb.finalize()

    @ti.kernel
    def _extrap(self, nl: ti.i32):
        """x (= E, the last solution) -> E + g_j (E - E_prev) on the unknowns of packed level j,
        limited to [E/2, 2E]; only where both are positive and the level's box has not moved
        (g_j = 0 otherwise).  Then E_prev = E (0 on covered cells, so newly uncovered cells
        are not extrapolated next time)."""
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            if self.mask[J4] == 1:
                e = ti.cast(self.x[J4], ti.f32)
                h = self.hist[J4]
                gj = self.hg[j]
                if gj > 0 and h > 0 and e > 0:
                    xn = ti.min(ti.max(e + gj * (e - h), 0.5 * e), 2.0 * e)
                    self.x[J4] = ti.cast(xn, self.x.dtype)
                self.hist[J4] = e
            else:
                self.hist[J4] = 0.0

    def extrapolate_start(self, levs, dts, factor):
        """set the CG start from the last two solutions (after pack with init_x = 1).
        The factor scales the linear step E_n - E_{n-1} by dts/dts_prev (at most 2)."""
        self._ensure_hist()
        nl = len(levs)
        keys = [(id(l), tuple(np.asarray(l.lo_np).ravel().tolist())) for l in levs]
        ratio = min(dts / self.hdt, 2.0) if self.hdt else 0.0
        g = np.zeros(self.L, np.float32)
        for j in range(nl):
            if self.hkeys[j] is not None and self.hkeys[j] == keys[j]:
                g[j] = factor * ratio
        self.hg.from_numpy(g)
        self._extrap(nl)
        self.hkeys = keys + [None] * (self.L - nl)
        self.hdt = dts
        return g[:nl]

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

    def _seg_build(self):
        """--rad-sums tree with --rad-fp64: group the interface list (made by pack_interface, in an order set by
        atomic counters) by fine cell and by coarse cell, each group in a fixed order (sorted by
        the other cell), so matvec_t and make_diag_t can add a cell's interface terms with one
        thread and no atomics.  Host sort, once per Newton pass."""
        nq = int(self.nif[None])
        nf = self.if_oc.shape[0]
        if nq == 0:
            self.nsc[None] = 0; self.nsp[None] = 0
            return
        N = self.N
        c = self.if_c.to_numpy()[:nq].astype(np.int64)
        pp = self.if_p.to_numpy()[:nq].astype(np.int64)
        flat = lambda a: ((a[:, 0] * N + a[:, 1]) * N + a[:, 2]) * N + a[:, 3]
        fc, fpp = flat(c), flat(pp)
        for key, other, of, sf, nf_ in ((fc, fpp, self.if_oc, self.if_sc, self.nsc),
                                        (fpp, fc, self.if_op, self.if_sp, self.nsp)):
            o = np.lexsort((other, key))
            ks = key[o]
            st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
            oa = np.zeros(nf, np.int32); oa[:nq] = o
            sa = np.zeros(nf + 1, np.int32); sa[:len(st)] = st; sa[len(st)] = nq
            of.from_numpy(oa); sf.from_numpy(sa); nf_[None] = len(st)

    @ti.func
    def _nb(self, src: ti.template(), J4, d, t):
        Jn = J4
        Jn[1 + d] = J4[1 + d] + (2 * t - 1)
        Jn[1 + d] = ti.min(ti.max(Jn[1 + d], 0), self.N - 1)     # coefficient is 0 there anyway
        return src[Jn]

    @ti.kernel
    def make_diag_t(self, nl: ti.i32):
        """make_diag with the interface terms gathered per cell (--rad-sums tree, no atomics)"""
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            kk = self.k[J4]
            self.diag[J4] = self.a[J4] + kk.sum() if self.mask[J4] == 1 else 1.0
        for g in range(self.nsc[None]):
            q0 = self.if_sc[g]; q1 = self.if_sc[g + 1]
            c4 = self.if_c[self.if_oc[q0]]
            acc = self.diag[c4]
            for e in range(q0, q1):
                acc += self.if_k[self.if_oc[e]]
            self.diag[c4] = acc
        for g in range(self.nsp[None]):
            q0 = self.if_sp[g]; q1 = self.if_sp[g + 1]
            p4 = self.if_p[self.if_op[q0]]
            acc = self.diag[p4]
            for e in range(q0, q1):
                acc += self.if_k[self.if_op[e]]
            self.diag[p4] = acc

    @ti.kernel
    def matvec_t(self, src: ti.template(), dst: ti.template(), nl: ti.i32):
        """matvec with the interface terms gathered per cell (--rad-sums tree): each cell's
        terms added by one thread in a fixed order, no atomic adds (rule 8: with --rad-fp64 the
        scatter version compiles to float64 atomics)"""
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            dst[J4] = self._mv_cell(src, J4)
        for g in range(self.nsc[None]):
            q0 = self.if_sc[g]; q1 = self.if_sc[g + 1]
            c4 = self.if_c[self.if_oc[q0]]
            acc = dst[c4]
            for e in range(q0, q1):
                q = self.if_oc[e]
                acc += self.if_k[q] * (src[c4] - src[self.if_p[q]])
            dst[c4] = acc
        for g in range(self.nsp[None]):
            q0 = self.if_sp[g]; q1 = self.if_sp[g + 1]
            p4 = self.if_p[self.if_op[q0]]
            acc = dst[p4]
            for e in range(q0, q1):
                q = self.if_op[e]
                acc -= self.if_k[q] * (src[self.if_c[q]] - src[p4])
            dst[p4] = acc

    @ti.kernel
    def matvec_dot_t(self, nl: ti.i32):
        """--rad-lean: Ap = A p as matvec_t (same arithmetic, same order per cell) and S[1] = p.Ap
        in the same kernel (tree sum, no atomics): the volume part per cell in pass 1, the
        interface part per group (p_c times the group's added terms, likewise for the coarse
        cells) stored in ifs_c/ifs_p and added to the thread totals before _tree_finish"""
        M = nl * self.N * self.N * self.N
        nk = (M + self.TT - 1) // self.TT
        for t in range(self.TT):
            a = ti.cast(0.0, ti.f64)
            for kk in range(nk):
                i = t + kk * self.TT
                if i < M:
                    J4 = self._cell(i)
                    v = self._mv_cell(self.p, J4)
                    self.Ap[J4] = v
                    a += ti.cast(self.p[J4], ti.f64) * ti.cast(v, ti.f64)
            self.part[t] = a
        for g in range(self.NIFC):                       # fixed range: no one-thread bound task
            if g < self.nsc[None]:
                q0 = self.if_sc[g]; q1 = self.if_sc[g + 1]
                c4 = self.if_c[self.if_oc[q0]]
                acc = self.Ap[c4]
                d = ti.cast(0.0, ti.f64)
                for e in range(q0, q1):
                    q = self.if_oc[e]
                    w = self.if_k[q] * (self.p[c4] - self.p[self.if_p[q]])
                    acc += w
                    d += ti.cast(w, ti.f64)
                self.Ap[c4] = acc
                self.ifs_c[g] = ti.cast(self.p[c4], ti.f64) * d
        for g in range(self.NIFC):
            if g < self.nsp[None]:
                q0 = self.if_sp[g]; q1 = self.if_sp[g + 1]
                p4 = self.if_p[self.if_op[q0]]
                acc = self.Ap[p4]
                d = ti.cast(0.0, ti.f64)
                for e in range(q0, q1):
                    q = self.if_op[e]
                    w = self.if_k[q] * (self.p[self.if_c[q]] - self.p[p4])
                    acc -= w
                    d -= ti.cast(w, ti.f64)
                self.Ap[p4] = acc
                self.ifs_p[g] = ti.cast(self.p[p4], ti.f64) * d
        for t in range(self.TT):
            a = self.part[t]
            g = t
            while g < self.nsc[None]:
                a += self.ifs_c[g]
                g += self.TT
            g = t
            while g < self.nsp[None]:
                a += self.ifs_p[g]
                g += self.TT
            self.part[t] = a
        self._tree_finish(1, False)

    @ti.kernel
    def newdir_lean(self, nl: ti.i32):
        """--rad-lean: newdir with z = r/diag formed here (update_t does not store it)"""
        beta = ti.cast(0.0, ti.f64)
        if self.S[0] > 0:
            beta = self.S[2] / self.S[0]
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            z = self.r[J4] / self.diag[J4]
            self.p[J4] = z + ti.cast(beta * ti.cast(self.p[J4], ti.f64), self.p.dtype)
        self.S[0] = self.S[2]

    @ti.func
    def _mv_cell(self, src: ti.template(), J4):
        v = src[J4]
        if self.mask[J4] == 1:
            xi = src[J4]
            v = self.a[J4] * xi
            kk = self.k[J4]
            for d in ti.static(range(3)):
                for t in ti.static(range(2)):
                    if kk[2 * d + t] != 0:
                        v += kk[2 * d + t] * (xi - self._nb(src, J4, d, t))
        return v

    def matvec(self, src, dst, nl):
        if self.gather_if:
            self.matvec_t(src, dst, nl)
        else:
            self.matvec_a(src, dst, nl)

    @ti.kernel
    def matvec_a(self, src: ti.template(), dst: ti.template(), nl: ti.i32):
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
    def resid_precond(self, nl: ti.i32, restart: ti.i32, prec: ti.i32):
        """r = rhs - Ap (Ap holds A x), z = r/diag, S[0] = r.z, S[1..3] = 0; p = z on restart.
        prec 0: only r (z, S[0] and p then come from the multigrid preconditioner)"""
        s = ti.cast(0.0, ti.f64)
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            r = self.rhs[J4] - self.Ap[J4] if self.mask[J4] == 1 else 0.0
            self.r[J4] = r
            if prec == 1:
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
    def update(self, nl: ti.i32, prec: ti.i32):
        alpha = ti.cast(0.0, ti.f64)
        if self.S[1] > 0:
            alpha = self.S[0] / self.S[1]
        s = ti.cast(0.0, ti.f64)
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            self.x[J4] += ti.cast(alpha * ti.cast(self.p[J4], ti.f64), self.x.dtype)
            r = self.r[J4] - ti.cast(alpha * ti.cast(self.Ap[J4], ti.f64), self.r.dtype)
            self.r[J4] = r
            if prec == 1:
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

    # ---------------------------------------------------------------- tree sums (opt-in)
    # --rad-sums tree (6 Dec): the same four CG kernels with their float64 sum (max for rel)
    # done without atomics.  Pass 1: TT threads; thread t does the per-cell work of cells
    # t, t + TT, t + 2 TT, ... (flat index over (level, i, j, k): neighbouring threads touch
    # neighbouring cells) and adds its cells' terms in a private float64 total, stored in
    # part[t].  Passes 2+3 (one thread block, _tree_finish): TU threads each add TT/TU of
    # those, then a shared-memory tree combines the TU results.  No atomic instructions, and
    # the order of the additions is fixed (the rest of the solve is still not bit-reproducible:
    # float32 atomic adds at the level interfaces in matvec and make_diag).
    @ti.func
    def _cell(self, i):
        N = self.N
        return ti.Vector([i // (N * N * N), (i // (N * N)) % N, (i // N) % N, i % N])

    @ti.func
    def _tree_finish(self, slot, mx: ti.template()):
        """passes 2 and 3 in one GPU task: one thread block of TU threads; thread u adds
        part[u], part[u + TU], ... (or takes their maximum), then the block combines its TU
        results in shared memory, halving each round (no atomics), and thread 0 stores
        S[slot].  (A version with a separate one-thread pass 3 needed one more launch per
        sum - 0.1 ms each under Windows.)"""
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
                        sh[u] = sh[u] + sh[u + st]     # not +=: Taichi makes += on shared memory atomic
                ti.simt.block.sync()
                st //= 2
            if u == 0:
                self.S[slot] = sh[0]

    @ti.kernel
    def resid_precond_t(self, nl: ti.i32, restart: ti.i32, prec: ti.i32):
        """resid_precond with the tree sum"""
        M = nl * self.N * self.N * self.N
        nk = (M + self.TT - 1) // self.TT
        for t in range(self.TT):
            a = ti.cast(0.0, ti.f64)
            for kk in range(nk):
                i = t + kk * self.TT
                if i < M:
                    J4 = self._cell(i)
                    r = self.rhs[J4] - self.Ap[J4] if self.mask[J4] == 1 else 0.0
                    self.r[J4] = r
                    if prec == 1:
                        z = r / self.diag[J4]
                        self.z[J4] = z
                        if restart == 1:
                            self.p[J4] = z
                        a += ti.cast(r, ti.f64) * ti.cast(z, ti.f64)
            self.part[t] = a
            if t == 0:                                 # in the loop: no extra serial task
                self.S[1] = 0.0; self.S[2] = 0.0; self.S[3] = 0.0
        self._tree_finish(0, False)

    @ti.kernel
    def dot_pAp_t(self, nl: ti.i32):
        """dot_pAp with the tree sum"""
        M = nl * self.N * self.N * self.N
        nk = (M + self.TT - 1) // self.TT
        for t in range(self.TT):
            a = ti.cast(0.0, ti.f64)
            for kk in range(nk):
                i = t + kk * self.TT
                if i < M:
                    J4 = self._cell(i)
                    a += ti.cast(self.p[J4], ti.f64) * ti.cast(self.Ap[J4], ti.f64)
            self.part[t] = a
        self._tree_finish(1, False)

    @ti.kernel
    def update_t(self, nl: ti.i32, prec: ti.i32):
        """update with the tree sum"""
        alpha = ti.cast(0.0, ti.f64)
        if self.S[1] > 0:
            alpha = self.S[0] / self.S[1]
        M = nl * self.N * self.N * self.N
        nk = (M + self.TT - 1) // self.TT
        for t in range(self.TT):
            a = ti.cast(0.0, ti.f64)
            for kk in range(nk):
                i = t + kk * self.TT
                if i < M:
                    J4 = self._cell(i)
                    # a plain store: += on a field compiles to an atomic add (float64 with --rad-fp64)
                    self.x[J4] = self.x[J4] + ti.cast(alpha * ti.cast(self.p[J4], ti.f64), self.x.dtype)
                    r = self.r[J4] - ti.cast(alpha * ti.cast(self.Ap[J4], ti.f64), self.r.dtype)
                    self.r[J4] = r
                    if prec == 1:
                        z = r / self.diag[J4]
                        if ti.static(not self.lean):        # --rad-lean: newdir_lean forms z itself
                            self.z[J4] = z
                        a += ti.cast(r, ti.f64) * ti.cast(z, ti.f64)
            self.part[t] = a
        self._tree_finish(2, False)

    @ti.kernel
    def rel_t(self, nl: ti.i32, Ef: ti.f32):
        """rel with the tree maximum"""
        M = nl * self.N * self.N * self.N
        nk = (M + self.TT - 1) // self.TT
        for t in range(self.TT):
            a = ti.cast(0.0, ti.f64)
            for kk in range(nk):
                i = t + kk * self.TT
                if i < M:
                    J4 = self._cell(i)
                    d = self.diag[J4] * ti.max(ti.abs(self.x[J4]), Ef)
                    a = ti.max(a, ti.cast(ti.abs(self.r[J4]) / ti.max(d, 1e-37), ti.f64))
            self.part[t] = a
        self._tree_finish(3, True)

    def _rp(self, nl, restart, prec):
        if self.sums == "tree":
            self.resid_precond_t(nl, restart, prec)
        else:
            self.resid_precond(nl, restart, prec)

    def _dot(self, nl):
        if self.sums == "tree":
            self.dot_pAp_t(nl)
        else:
            self.dot_pAp(nl)

    def _upd(self, nl, prec):
        if self.sums == "tree":
            self.update_t(nl, prec)
        else:
            self.update(nl, prec)

    def _rel(self, nl, Ef):
        if self.sums == "tree":
            self.rel_t(nl, Ef)
        else:
            self.rel(nl, Ef)

    # ---------------------------------------------------------------- fused CG (opt-in)
    # Per iteration two kernels (5 GPU tasks: two one-thread preludes for beta and alpha)
    # instead of four kernels (~12 tasks).  Same algebra as matvec/dot_pAp/update/newdir:
    #   K1 (dir_matvec): one-thread prelude: beta = rz_k / rz_(k-1), shift rz_k into fR,
    #       zero the sums; then p_k = z_k + beta p_(k-1) written into the other direction
    #       buffer, Ap = A p_k, p.Ap summed (volume part p_i (A p)_i plus interface part
    #       kq (p_c - p_p)^2: the same sum, rounded differently).  Neighbours' p_k are
    #       formed on the fly from z and p_(k-1).
    #   K2 (update_f): one-thread prelude alpha = rz_k / pAp_k; x, r, z; rz_(k+1) summed.
    # The loops only add to the 0-D scalars (a plain store to a scalar in a loop turns
    # Taichi's per-block reduction off: tested, 4.5 vs 0.2 ms for a 2M-cell sum).
    @ti.func
    def _pd(self, po: ti.template(), J4, beta, mode):
        """direction p_k at J4 (beta in working precision: this is evaluated for the cell and
        its 6 neighbours, and f64 arithmetic is 1/32 speed on GeForce cards; the original
        newdir multiplies in f64 - a round-off difference)"""
        v = po[J4]
        if mode == 0:
            v = self.z[J4] + beta * po[J4]
        return v

    @ti.kernel
    def dir_matvec(self, po: ti.template(), pn: ti.template(), nl: ti.i32, nq: ti.i32, mode: ti.i32):
        if mode == 0:
            b = ti.cast(0.0, ti.f64)
            if self.fR[None] > 0:
                b = self.fRn[None] / self.fR[None]
            self.fbeta[None] = b
            self.fR[None] = self.fRn[None]
        self.fRn[None] = 0.0
        self.fP[None] = 0.0
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            beta = ti.cast(self.fbeta[None], self.z.dtype)
            xi = self._pd(po, J4, beta, mode)
            pn[J4] = xi
            v = xi
            if self.mask[J4] == 1:
                v = self.a[J4] * xi
                kk = self.k[J4]
                for d in ti.static(range(3)):
                    for t in ti.static(range(2)):
                        if kk[2 * d + t] != 0:
                            Jn = J4
                            Jn[1 + d] = ti.min(ti.max(J4[1 + d] + (2 * t - 1), 0), self.N - 1)
                            v += kk[2 * d + t] * (xi - self._pd(po, Jn, beta, mode))
            self.Ap[J4] = v
            self.fP[None] += ti.cast(xi, ti.f64) * ti.cast(v, ti.f64)
        for q in range(nq):
            c4 = self.if_c[q]; p4 = self.if_p[q]; kq = self.if_k[q]
            dlt = pn[c4] - pn[p4]
            ti.atomic_add(self.Ap[c4], kq * dlt)
            ti.atomic_add(self.Ap[p4], -kq * dlt)
            self.fP[None] += ti.cast(kq, ti.f64) * ti.cast(dlt, ti.f64) * ti.cast(dlt, ti.f64)

    @ti.kernel
    def update_f(self, p: ti.template(), nl: ti.i32, prec: ti.i32):
        al = ti.cast(0.0, ti.f64)                  # one thread (an f64 division per cell is slow)
        if self.fP[None] > 0:
            al = self.fR[None] / self.fP[None]
        self.falpha[None] = al
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            alpha = self.falpha[None]
            self.x[J4] += ti.cast(alpha * ti.cast(p[J4], ti.f64), self.x.dtype)
            r = self.r[J4] - ti.cast(alpha * ti.cast(self.Ap[J4], ti.f64), self.r.dtype)
            self.r[J4] = r
            if prec == 1:
                z = r / self.diag[J4]
                self.z[J4] = z
                self.fRn[None] += ti.cast(r, ti.f64) * ti.cast(z, ti.f64)

    @ti.kernel
    def newdir_f(self, po: ti.template(), nl: ti.i32):
        """end of a block of fused iterations: p = z + beta p_old into self.p (as newdir),
        S[0] = latest r.z"""
        beta = ti.cast(0.0, ti.f64)
        if self.fR[None] > 0:
            beta = self.fRn[None] / self.fR[None]
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            self.p[J4] = self.z[J4] + ti.cast(beta * ti.cast(po[J4], ti.f64), self.p.dtype)
        self.S[0] = self.fRn[None]

    @ti.kernel
    def save_rz(self):
        """--few-reads: keep the recursive r.z of the block on the device (S[4])"""
        self.S[4] = self.S[0]

    @ti.kernel
    def drift_restart(self, nl: ti.i32):
        """--few-reads: the restart test of solve() on the device: if the true r.z (S[0],
        after the residual replacement) is not finite or differs from the recursive one
        (S[4]) by more than 1e-3, restart the directions (p = z, as resid_precond(restart=1))"""
        rz = self.S[0]; rec = self.S[4]
        f = 0.0
        if not (ti.abs(rz) <= 1e300) or ti.abs(rz - rec) > 1e-3 * ti.abs(rz):
            f = 1.0
        self.S[5] = f
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            if self.S[5] > 0:
                self.p[j, i0, i1, i2] = self.z[j, i0, i1, i2]

    @ti.kernel
    def seed_f(self):
        self.fR[None] = self.S[0]

    @ti.kernel
    def copy_zp(self, nl: ti.i32):
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            self.p[j, i0, i1, i2] = self.z[j, i0, i1, i2]

    # ---------------------------------------------------------------- polynomial preconditioner (opt-in)
    # --rad-precond poly (8 Dec): z = s(D^-1 B) D^-1 r with s(l) = 2 - l / c, i.e.
    #   z = 2 y - (B y) / (c D),  y = D^-1 r,
    # B = the operator within each level (the couplings between levels left out, their diagonal part
    # kept in D, as the multigrid preconditioner does).  M^-1 = 2 D^-1 - D^-1 B D^-1 / c is symmetric,
    # and positive definite because D^-1 B has its eigenvalues in (0, 2) (diagonally dominant, a > 0)
    # and c >= 1.  For c = 1 it maps an eigenvalue l of the Jacobi-scaled operator to l (2 - l): the
    # small ones (slow modes) doubled, the largest pulled down - a condition number up to ~4x smaller,
    # i.e. up to ~2x fewer CG iterations, for one extra pass over the cells and their neighbours.
    @ti.kernel
    def poly_y(self, nl: ti.i32):
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            v = ti.cast(0.0, self.y.dtype)
            if self.mask[J4] == 1:
                v = self.r[J4] / self.diag[J4]
            self.y[J4] = v

    @ti.kernel
    def poly_t(self, nl: ti.i32, slot: ti.template(), c: ti.f64):
        """z = 2 y - (B y) / (c diag); S[slot] = r.z (tree sum, no atomics)"""
        M = nl * self.N * self.N * self.N
        nk = (M + self.TT - 1) // self.TT
        for t in range(self.TT):
            a = ti.cast(0.0, ti.f64)
            for kk in range(nk):
                i = t + kk * self.TT
                if i < M:
                    J4 = self._cell(i)
                    zz = ti.cast(0.0, ti.f64)
                    if self.mask[J4] == 1:
                        yi = ti.cast(self.y[J4], ti.f64)
                        By = ti.cast(self._mv_cell(self.y, J4), ti.f64)
                        zz = 2.0 * yi - By / (c * ti.cast(self.diag[J4], ti.f64))
                        a += ti.cast(self.r[J4], ti.f64) * zz
                    self.z[J4] = ti.cast(zz, self.z.dtype)
            self.part[t] = a
        self._tree_finish(slot, False)

    def _poly(self, nl, slot):
        self.poly_y(nl)
        self.poly_t(nl, slot, float(self.poly_c))

    # ---------------------------------------------------------------- multigrid preconditioner (opt-in)
    # z = M r with M one V-cycle per level (levels independent: the operator without the
    # couplings between levels, but with their diagonal part), all levels in one launch.
    # Fine grid: the packed operator itself (A x = diag x - sum k x_nb).  Coarse grids N/2 ..
    # 4: aggregation (piecewise-constant transfer, Galerkin operator: a coarse cell sums its
    # children's diag - sum k and the fine faces on each coarse face), as starsim/mg.py.
    # Covered cells take no part (a = 0, faces 0; a coarse cell without unknowns has d = 0
    # and stays 0).  Damped Jacobi, equal sweeps before and after, restriction = transpose
    # of prolongation, fixed sweeps on the coarsest grid: M is symmetric, so CG stays CG.
    @ti.func
    def _fAx(self, src: ti.template(), J4):
        ax = self.diag[J4] * src[J4]
        kk = self.k[J4]
        for d in ti.static(range(3)):
            for t in ti.static(range(2)):
                if kk[2 * d + t] != 0:
                    ax -= kk[2 * d + t] * self._nb(src, J4, d, t)
        return ax

    @ti.kernel
    def mg_fsweep(self, src: ti.template(), dst: ti.template(), nl: ti.i32, zero: ti.i32, om: ti.f32):
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            v = 0.0
            if self.mask[J4] == 1:
                if zero == 1:
                    v = om * self.r[J4] / self.diag[J4]
                else:
                    v = src[J4] + om * (self.r[J4] - self._fAx(src, J4)) / self.diag[J4]
            dst[J4] = v

    @ti.kernel
    def mg_fcoarsen(self, nl: ti.i32, n: ti.i32):
        for j, a0, a1, a2 in ti.ndrange(nl, n, n, n):
            acc = 0.0
            for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                J4 = ti.Vector([j, 2 * a0 + d[0], 2 * a1 + d[1], 2 * a2 + d[2]])
                if self.mask[J4] == 1:
                    acc += self.diag[J4] - self.k[J4].sum()
            wx = 0.0; wy = 0.0; wz = 0.0
            for p, q in ti.static(ti.ndrange(2, 2)):
                wx += self.k[j, 2 * a0 + 1, 2 * a1 + p, 2 * a2 + q][1]
                wy += self.k[j, 2 * a0 + p, 2 * a1 + 1, 2 * a2 + q][3]
                wz += self.k[j, 2 * a0 + p, 2 * a1 + q, 2 * a2 + 1][5]
            C = (a0 * n + a1) * n + a2
            self.ca[j, C] = acc
            self.cwx[j, C] = wx if a0 < n - 1 else 0.0
            self.cwy[j, C] = wy if a1 < n - 1 else 0.0
            self.cwz[j, C] = wz if a2 < n - 1 else 0.0

    @ti.kernel
    def mg_ccoarsen(self, nl: ti.i32, of: ti.i32, nf: ti.i32, oc: ti.i32, nc: ti.i32):
        for j, a0, a1, a2 in ti.ndrange(nl, nc, nc, nc):
            acc = 0.0
            for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                acc += self.ca[j, of + ((2 * a0 + d[0]) * nf + 2 * a1 + d[1]) * nf + 2 * a2 + d[2]]
            wx = 0.0; wy = 0.0; wz = 0.0
            for p, q in ti.static(ti.ndrange(2, 2)):
                wx += self.cwx[j, of + ((2 * a0 + 1) * nf + 2 * a1 + p) * nf + 2 * a2 + q]
                wy += self.cwy[j, of + ((2 * a0 + p) * nf + 2 * a1 + 1) * nf + 2 * a2 + q]
                wz += self.cwz[j, of + ((2 * a0 + p) * nf + 2 * a1 + q) * nf + 2 * a2 + 1]
            C = oc + (a0 * nc + a1) * nc + a2
            self.ca[j, C] = acc
            self.cwx[j, C] = wx if a0 < nc - 1 else 0.0
            self.cwy[j, C] = wy if a1 < nc - 1 else 0.0
            self.cwz[j, C] = wz if a2 < nc - 1 else 0.0

    @ti.func
    def _cAxD(self, src: ti.template(), j, off, n, i0, i1, i2):
        I = off + (i0 * n + i1) * n + i2
        xi = src[j, I]
        d = self.ca[j, I]
        s = d * xi
        if i0 < n - 1:
            w = self.cwx[j, I]; s += w * (xi - src[j, I + n * n]); d += w
        if i0 > 0:
            w = self.cwx[j, I - n * n]; s += w * (xi - src[j, I - n * n]); d += w
        if i1 < n - 1:
            w = self.cwy[j, I]; s += w * (xi - src[j, I + n]); d += w
        if i1 > 0:
            w = self.cwy[j, I - n]; s += w * (xi - src[j, I - n]); d += w
        if i2 < n - 1:
            w = self.cwz[j, I]; s += w * (xi - src[j, I + 1]); d += w
        if i2 > 0:
            w = self.cwz[j, I - 1]; s += w * (xi - src[j, I - 1]); d += w
        return s, d

    @ti.func
    def _cD(self, j, off, n, i0, i1, i2):
        I = off + (i0 * n + i1) * n + i2
        d = self.ca[j, I]
        if i0 < n - 1:
            d += self.cwx[j, I]
        if i0 > 0:
            d += self.cwx[j, I - n * n]
        if i1 < n - 1:
            d += self.cwy[j, I]
        if i1 > 0:
            d += self.cwy[j, I - n]
        if i2 < n - 1:
            d += self.cwz[j, I]
        if i2 > 0:
            d += self.cwz[j, I - 1]
        return d

    @ti.kernel
    def mg_csweep(self, src: ti.template(), dst: ti.template(), nl: ti.i32, off: ti.i32, n: ti.i32,
                  zero: ti.i32, om: ti.f32):
        for j, i0, i1, i2 in ti.ndrange(nl, n, n, n):
            I = off + (i0 * n + i1) * n + i2
            v = 0.0
            if zero == 1:
                d = self._cD(j, off, n, i0, i1, i2)
                if d > 0:
                    v = om * self.cb[j, I] / d
            else:
                s, d = self._cAxD(src, j, off, n, i0, i1, i2)
                if d > 0:
                    v = src[j, I] + om * (self.cb[j, I] - s) / d
            dst[j, I] = v

    @ti.kernel
    def mg_frestrict(self, src: ti.template(), nl: ti.i32, n: ti.i32):
        """residual of the fine smoother summed onto coarse grid 0 (its b)"""
        for j, a0, a1, a2 in ti.ndrange(nl, n, n, n):
            s = 0.0
            for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                J4 = ti.Vector([j, 2 * a0 + d[0], 2 * a1 + d[1], 2 * a2 + d[2]])
                if self.mask[J4] == 1:
                    s += self.r[J4] - self._fAx(src, J4)
            self.cb[j, (a0 * n + a1) * n + a2] = s

    @ti.kernel
    def mg_crestrict(self, src: ti.template(), nl: ti.i32, of: ti.i32, nf: ti.i32, oc: ti.i32, nc: ti.i32):
        for j, a0, a1, a2 in ti.ndrange(nl, nc, nc, nc):
            s = 0.0
            for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                i0 = 2 * a0 + d[0]; i1 = 2 * a1 + d[1]; i2 = 2 * a2 + d[2]
                ax, dd = self._cAxD(src, j, of, nf, i0, i1, i2)
                s += self.cb[j, of + (i0 * nf + i1) * nf + i2] - ax
            self.cb[j, oc + (a0 * nc + a1) * nc + a2] = s

    @ti.kernel
    def mg_cprolong(self, dst: ti.template(), src: ti.template(), nl: ti.i32, of: ti.i32, nf: ti.i32,
                    oc: ti.i32, nc: ti.i32):
        for j, i0, i1, i2 in ti.ndrange(nl, nf, nf, nf):
            dst[j, of + (i0 * nf + i1) * nf + i2] += src[j, oc + ((i0 // 2) * nc + i1 // 2) * nc + i2 // 2]

    @ti.kernel
    def mg_fprolong(self, dst: ti.template(), src: ti.template(), nl: ti.i32, nc: ti.i32):
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            if self.mask[J4] == 1:
                dst[J4] += src[j, ((i0 // 2) * nc + i1 // 2) * nc + i2 // 2]

    @ti.kernel
    def mg_finish(self, src: ti.template(), nl: ti.i32, slot: ti.i32):
        """z = smoothed result (0 in covered cells); S[slot] = r.z (slot -1: the fused
        CG's rz_(k+1))"""
        s = ti.cast(0.0, ti.f64)
        for j, i0, i1, i2 in ti.ndrange(nl, self.N, self.N, self.N):
            J4 = ti.Vector([j, i0, i1, i2])
            z = src[J4] if self.mask[J4] == 1 else 0.0
            self.z[J4] = z
            s += ti.cast(self.r[J4], ti.f64) * ti.cast(z, ti.f64)
        if slot >= 0:
            self.S[slot] = s
        else:
            self._set_fRn(s)

    @ti.func
    def _set_fRn(self, s):
        if ti.static(self.fused):
            self.fRn[None] = s

    def _mg_build(self, nl):
        self.mg_fcoarsen(nl, self.cn[0])
        for g in range(len(self.cn) - 1):
            self.mg_ccoarsen(nl, self.co[g], self.cn[g], self.co[g + 1], self.cn[g + 1])

    def _mg_apply(self, nl, slot):
        """z = M r; S[slot] = r.z (slot -1: into the fused CG's sum)"""
        om, nu = self.mg_omega, self.mg_sweeps
        bufs = (self.z, self.zt)
        c = 0                                                    # index of the current fine iterate
        self.mg_fsweep(bufs[c], bufs[c], nl, 1, om)              # first sweep from x = 0
        for _ in range(nu - 1):
            self.mg_fsweep(bufs[c], bufs[1 - c], nl, 0, om); c = 1 - c
        cb = (self.cx, self.cx2)
        cc = [0] * len(self.cn)
        G = len(self.cn)
        self.mg_frestrict(bufs[c], nl, self.cn[0])
        for g in range(G):                                       # down
            n, off = self.cn[g], self.co[g]
            k = self.mg_coarse if g == G - 1 else nu
            self.mg_csweep(cb[0], cb[0], nl, off, n, 1, om); cc[g] = 0
            for _ in range(k - 1):
                self.mg_csweep(cb[cc[g]], cb[1 - cc[g]], nl, off, n, 0, om); cc[g] = 1 - cc[g]
            if g < G - 1:
                self.mg_crestrict(cb[cc[g]], nl, off, n, self.co[g + 1], self.cn[g + 1])
        for g in range(G - 2, -1, -1):                           # up
            n, off = self.cn[g], self.co[g]
            self.mg_cprolong(cb[cc[g]], cb[cc[g + 1]], nl, off, n, self.co[g + 1], self.cn[g + 1])
            for _ in range(nu):
                self.mg_csweep(cb[cc[g]], cb[1 - cc[g]], nl, off, n, 0, om); cc[g] = 1 - cc[g]
        self.mg_fprolong(bufs[c], cb[cc[0]], nl, self.cn[0])
        for _ in range(nu):
            self.mg_fsweep(bufs[c], bufs[1 - c], nl, 0, om); c = 1 - c
        self.mg_finish(bufs[c], nl, slot)

    # ---------------------------------------------------------------- driver
    def _resid(self, nl, restart):
        """r = rhs - A x, z = M r, S[0] = r.z (p = z on restart)"""
        if self.precond == "mg":
            self._rp(nl, restart, 0)                         # r; S[0..3] = 0
            self._mg_apply(nl, 0)
            if restart == 1:
                self.copy_zp(nl)
        elif self.precond == "poly":
            self._rp(nl, restart, 0)
            self._poly(nl, 0)
            if restart == 1:
                self.copy_zp(nl)
        else:
            self._rp(nl, restart, 1)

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
        # --rad-atol (opt-in, 8 Dec): converged where |r|/diag <= max(rtol |E|, atol E_floor); the
        # original test is atol = rtol (the floor Ef enters the stopping measure only)
        atol = getattr(H, "rad_atol", None)
        if atol is not None and atol > 0:
            Ef = Ef * float(atol) / float(rtol)
        lops = [ti.Vector(l.lo_np.astype(np.float32).tolist()) for l in levs]
        mg = self.precond == "mg"
        poly = self.precond == "poly"
        if poly:
            self.poly_c = float(getattr(H, "rad_poly_c", 1.0) or 1.0)
        few = bool(getattr(H, "few_reads", False))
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
            if self.gather_if:
                self._seg_build()
                self.make_diag_t(nl)
            else:
                self.make_diag(nl)
            nq = int(self.nif[None]) if self.fused else 0
            if npass == 0 and float(getattr(H, "rad_extrap", 0.0)) > 0:
                self.extrapolate_start(levs, dts, float(H.rad_extrap))
            if mg:
                self._mg_build(nl)
            self.matvec(self.x, self.Ap, nl)
            self._resid(nl, 1)
            self._rel(nl, Ef)
            r = float(self.S[3])
            it = 0
            fails = 0
            if self.on_check is not None:
                self.on_check(npass, 0, r, nl)
            while it < maxit and not (r <= rtol):
                if not np.isfinite(r):
                    fails += 1
                    if fails > 1:
                        return None
                    for j, l in enumerate(levs):
                        self.pack(j, l, dts, sc[j], 1 if j == 0 else 0, kD, kvac, 1)
                    if mg:
                        self._mg_build(nl)
                    self.matvec(self.x, self.Ap, nl)
                    self._resid(nl, 1)
                    self._rel(nl, Ef); r = float(self.S[3])
                    continue
                if self.fused:
                    self.seed_f()
                    po, pn = self.p, self.p2
                    for k in range(check):
                        self.dir_matvec(po, pn, nl, nq, 1 if k == 0 else 0)
                        self.update_f(pn, nl, 0 if mg else 1)
                        if mg:
                            self._mg_apply(nl, -1)
                        po, pn = pn, po
                        it += 1
                    self.newdir_f(po, nl)
                elif self.lean:
                    for _ in range(check):
                        self.matvec_dot_t(nl)
                        self.update_t(nl, 1)
                        self.newdir_lean(nl)
                        it += 1
                else:
                    for _ in range(check):
                        self.matvec(self.p, self.Ap, nl)
                        self._dot(nl)
                        self._upd(nl, 0 if (mg or poly) else 1)
                        if mg:
                            self._mg_apply(nl, 2)
                        if poly:
                            self._poly(nl, 2)
                        self.newdir(nl)
                        it += 1
                # residual replacement; restart the directions if the recursive residual drifted
                if few:                                   # same test on the device: no host reads
                    self.save_rz()
                    self.matvec(self.x, self.Ap, nl)
                    self._resid(nl, 0)
                    self.drift_restart(nl)
                else:
                    rz_rec = float(self.S[0])
                    self.matvec(self.x, self.Ap, nl)
                    self._resid(nl, 0)
                    rz_t = float(self.S[0])
                    if not np.isfinite(rz_t) or abs(rz_t - rz_rec) > 1e-3 * abs(rz_t):
                        self._resid(nl, 1)
                self._rel(nl, Ef)
                r = float(self.S[3])
                if self.on_check is not None:            # test hook (tools/t_radstop.py)
                    self.on_check(npass, it, r, nl)
            total += it
            for j, l in enumerate(levs):
                self.unpack(j, l)
            if npass < newton:
                for l in levs:
                    l.newton_update(dts)
        for l in levs:
            l.c_store()
        return total
