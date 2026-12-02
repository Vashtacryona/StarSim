"""Geometric multigrid V-cycle used as a preconditioner for the radiation
(flux-limited diffusion) conjugate-gradient solve.

The operator on each mesh level is
    (A x)_I = a_I x_I + sum over faces  w_IJ (x_I - x_J)
with a_I the absorption + boundary terms and w_IJ = dt D_face / dx^2.
Coarse grids (N/2, N/4, ... down to 4^3) are built by aggregation: a coarse
cell sums the a of its 8 children and the face weights of the 4 child faces
that lie on each coarse face (the Galerkin operator for piecewise-constant
transfer).  The cycle is symmetric (equal Jacobi sweeps before and after,
restriction = transpose of prolongation), so CG stays valid.

All grids of one mesh level live in flat 1-D arrays, so each kernel is
compiled once and reused for every grid size.
"""
import numpy as np
import taichi as ti


@ti.data_oriented
class Multigrid:
    def __init__(self, N, fp=ti.f32, n_coarsest=4, sweeps=2, omega=0.8, coarse_sweeps=12, alpha=1.0):
        self.N = N
        self.sizes, self.offs = [], []
        n, off = N, 0
        while True:
            self.sizes.append(n); self.offs.append(off); off += n ** 3
            if n <= n_coarsest or n % 2:
                break
            n //= 2
        tot = off
        f = lambda: ti.field(fp, tot)
        self.a, self.wx, self.wy, self.wz = f(), f(), f(), f()
        self.x, self.b, self.r = f(), f(), f()
        self.sweeps, self.omega, self.coarse_sweeps, self.alpha = sweeps, omega, coarse_sweeps, alpha

    @ti.func
    def idx(self, off, n, i, j, k):
        return off + (i * n + j) * n + k

    @ti.func
    def Ax_and_D(self, off, n, i, j, k):
        I = self.idx(off, n, i, j, k)
        xi = self.x[I]
        s = self.a[I] * xi
        d = self.a[I]
        # +x/-x faces
        if i < n - 1:
            w = self.wx[I]; s += w * (xi - self.x[self.idx(off, n, i + 1, j, k)]); d += w
        if i > 0:
            J = self.idx(off, n, i - 1, j, k); w = self.wx[J]; s += w * (xi - self.x[J]); d += w
        if j < n - 1:
            w = self.wy[I]; s += w * (xi - self.x[self.idx(off, n, i, j + 1, k)]); d += w
        if j > 0:
            J = self.idx(off, n, i, j - 1, k); w = self.wy[J]; s += w * (xi - self.x[J]); d += w
        if k < n - 1:
            w = self.wz[I]; s += w * (xi - self.x[self.idx(off, n, i, j, k + 1)]); d += w
        if k > 0:
            J = self.idx(off, n, i, j, k - 1); w = self.wz[J]; s += w * (xi - self.x[J]); d += w
        return s, d

    @ti.kernel
    def _residual(self, off: ti.i32, n: ti.i32):
        for i, j, k in ti.ndrange(n, n, n):
            I = self.idx(off, n, i, j, k)
            s, d = self.Ax_and_D(off, n, i, j, k)
            self.r[I] = self.b[I] - s

    @ti.kernel
    def _jacobi(self, off: ti.i32, n: ti.i32, omega: ti.f32):
        for i, j, k in ti.ndrange(n, n, n):
            I = self.idx(off, n, i, j, k)
            s, d = self.Ax_and_D(off, n, i, j, k)
            # uses r from the residual pass (x is not changed until all residuals exist)
            self.x[I] += omega * self.r[I] / d

    @ti.kernel
    def _zero_x(self, off: ti.i32, n: ti.i32):
        for I in range(off, off + n * n * n):
            self.x[I] = 0.0

    @ti.kernel
    def _restrict(self, of: ti.i32, nf: ti.i32, oc: ti.i32, nc: ti.i32):
        for i, j, k in ti.ndrange(nc, nc, nc):
            s = 0.0
            for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                s += self.r[self.idx(of, nf, 2 * i + d[0], 2 * j + d[1], 2 * k + d[2])]
            C = self.idx(oc, nc, i, j, k)
            self.b[C] = s
            self.x[C] = 0.0

    @ti.kernel
    def _prolong(self, of: ti.i32, nf: ti.i32, oc: ti.i32, nc: ti.i32, alpha: ti.f32):
        for i, j, k in ti.ndrange(nf, nf, nf):
            self.x[self.idx(of, nf, i, j, k)] += alpha * self.x[self.idx(oc, nc, i // 2, j // 2, k // 2)]

    @ti.kernel
    def _coarsen(self, of: ti.i32, nf: ti.i32, oc: ti.i32, nc: ti.i32):
        for i, j, k in ti.ndrange(nc, nc, nc):
            C = self.idx(oc, nc, i, j, k)
            a = 0.0
            for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                a += self.a[self.idx(of, nf, 2 * i + d[0], 2 * j + d[1], 2 * k + d[2])]
            self.a[C] = a
            wx = 0.0; wy = 0.0; wz = 0.0
            for p, q in ti.static(ti.ndrange(2, 2)):
                wx += self.wx[self.idx(of, nf, 2 * i + 1, 2 * j + p, 2 * k + q)]
                wy += self.wy[self.idx(of, nf, 2 * i + p, 2 * j + 1, 2 * k + q)]
                wz += self.wz[self.idx(of, nf, 2 * i + p, 2 * j + q, 2 * k + 1)]
            self.wx[C] = wx if i < nc - 1 else 0.0
            self.wy[C] = wy if j < nc - 1 else 0.0
            self.wz[C] = wz if k < nc - 1 else 0.0

    def build(self):
        """coarse operators from the finest one (call after the fine a, w are set)"""
        for l in range(len(self.sizes) - 1):
            self._coarsen(self.offs[l], self.sizes[l], self.offs[l + 1], self.sizes[l + 1])

    def _smooth(self, l, k):
        for _ in range(k):
            self._residual(self.offs[l], self.sizes[l])
            self._jacobi(self.offs[l], self.sizes[l], self.omega)

    def vcycle(self, l=0):
        """approximately solve A x = b on grid l (x starts at zero)"""
        if l == 0:
            self._zero_x(self.offs[0], self.sizes[0])
        if l == len(self.sizes) - 1:
            self._smooth(l, self.coarse_sweeps)
            return
        self._smooth(l, self.sweeps)
        self._residual(self.offs[l], self.sizes[l])
        self._restrict(self.offs[l], self.sizes[l], self.offs[l + 1], self.sizes[l + 1])
        self.vcycle(l + 1)
        self._prolong(self.offs[l], self.sizes[l], self.offs[l + 1], self.sizes[l + 1], self.alpha)
        self._smooth(l, self.sweeps)
