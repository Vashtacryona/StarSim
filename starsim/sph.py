"""Grid-free kinetic pressure (opt-in: --kp-method sph).

The mesh version of the kinetic-pressure mode measured the momentum flux of the
particles' random motions on the refinement grids and pushed the particles with
its divergence.  Kinetic-pressure particles do not stream with their random
velocity w, so they are 'cold' in position, and a grid force on cold particles
imprints the grid (particles collect at fixed places in the cells, jets along the
axes, energy drift: the finite-grid instability of particle-mesh codes).

Here the pressure is measured among neighbouring particles instead, as in
smoothed-particle hydrodynamics.  Each relevant particle i has a smoothing length
h_i chosen so that about n_ngb neighbours lie within 2 h_i (Wendland C2 kernel,
which does not clump particles in pairs), and

    density     rho_i = sum_j m_j W(r_ij, h_i)
    pressure    P_i   = rho_i |w_i|^2 / 3        (momentum flux of its random motion;
                                                  no equation of state is assumed)
    force       a_i   = - sum_j m_j [ P_i/rho_i^2 grad_i W(h_i) + P_j/rho_j^2 grad_i W(h_j) ]
    heating     d(|w_i|^2/2)/dt = P_i/rho_i^2 sum_j m_j (v_i - v_j) . grad_i W(h_i)

Forces act in equal and opposite pairs (momentum exact) and the heating is the
work the pair force does on the relative motion (energy exact for a common time
step), so no grid enters.  Shocks (the accretion shock of the first core) are
thinner than the particle spacing; there the pair viscosity of Monaghan (alpha=1,
beta=2, approaching pairs only) turns the relative motion of the pair into random
motion of both, conserving momentum and energy.  It stands for the unresolved
shock layer, as the bulk-deviation relaxation did in the mesh version.

Free-streaming (DSMC) particles next to the kinetic-pressure region take part as
neighbours: their pressure is rho kT/(mu m_H) from their statistics cell and their
velocity the cell's mean flow; they push on kinetic-pressure particles but get no
force back (they feel pressure by streaming).

Neighbours are found with cell lists on the nested refinement grids: a particle
searches the 27 cells around it on the finest grid whose cell is at least 2 h wide.
"""
import os
import numpy as np
import taichi as ti

KP_ONESIDED = os.environ.get('KP_ONESIDED') == '1'   # test switch: previous one-sided interface forces

SCAN_B = 512
RHO_UNIT = 1.98847e33 / (1.495978707e13 ** 3)    # g/cm^3 per M_sun/AU^3


@ti.data_oriented
class KPSPH:
    def __init__(self, gas, max_levels, N, n_ngb=64, cap_factor=8):
        self.gas = gas
        self.ML = int(max_levels); self.N = int(N)
        self.n_ngb = float(n_ngb)
        n = gas.n_max
        self.h = ti.field(ti.f32, n)
        self.rho = ti.field(ti.f32, n)          # [M_sun/AU^3]
        self.omega = ti.field(ti.f32, n)        # grad-h factor (1 where h was held by a floor or cap)
        self.hfix = ti.field(ti.i8, n)          # 1: h set by the floor or cap, not by the neighbour count
        self.cnt = ti.field(ti.f32, n)          # neighbours inside 2h (incl. itself)
        self.slev = ti.field(ti.i32, n)
        self.rel = ti.field(ti.i8, n)
        self.pr = ti.field(ti.f32, n)           # P/rho^2  [(km/s)^2 AU^3/M_sun]
        self.cs = ti.field(ti.f32, n)           # sound speed [km/s]
        self.vn = ti.Vector.field(3, ti.f32, n)  # velocity as a neighbour (bulk v, or mean flow)
        self.lo = ti.Vector.field(3, ti.f32, self.ML)
        self.dx = ti.field(ti.f32, self.ML)
        self.nlev = ti.field(ti.i32, ())
        self.lmin = ti.field(ti.i32, ())
        nc = self.ML * self.N ** 3
        self.ncells = nc
        self.counts = ti.field(ti.i32, nc)
        self.starts = ti.field(ti.i32, nc)
        self.cursor = ti.field(ti.i32, nc)
        self.blocksum = ti.field(ti.i32, nc // SCAN_B + 2)
        self.cap = int(n * cap_factor)
        self.entries = ti.field(ti.i32, self.cap)
        self.total = ti.field(ti.i32, ())
        self.par = ti.field(ti.f32, 5)          # n_ngb, alpha, beta, rho_rel [g/cm^3], h floor / leaf cell
        self.w2s = ti.field(ti.f32, n)
        self.vsig = ti.field(ti.f32, n)          # signal speed [km/s] (SPH Courant condition)
        self.dtl = ti.field(ti.f32, self.ML)     # per level: min h / v_sig [AU/(km/s)]
        self.h_floor = 0.25                      # floor on h in leaf cells: clumps inherited from the mesh mode
                                                 # (or split pairs) would otherwise shrink h, and the step, without limit
        self.need_smooth = True                 # first call: smooth inherited random energies (see compute)
        self.alpha, self.beta = 1.0, 2.0
        self.rho_rel = 1e-14
        self.relax_passes = 3

    # ------------------------------------------------------------ geometry
    def set_levels(self, levels):
        lo = np.zeros((self.ML, 3), np.float32); dx = np.zeros(self.ML, np.float32)
        for k, l in enumerate(levels):
            lo[k] = np.asarray(l.lo_np, np.float32)
            dx[k] = l.dx
        self.lo.from_numpy(lo); self.dx.from_numpy(dx)
        self.nlev[None] = len(levels)

    @ti.func
    def _cell(self, x, l):
        u = (x - self.lo[l]) / self.dx[l]
        return ti.cast(ti.floor(u), ti.i32)

    @ti.func
    def _flat(self, l, c):
        N = self.N
        return (l * N + c[0]) * N * N + c[1] * N + c[2]

    @ti.func
    def _search_level(self, p):
        """finest level containing p whose cells are >= 2h wide, with the 27-cell
        block inside the grid; never coarser than lmin (the lists start there)"""
        N = self.N
        L = self.gas.lev_leaf[p]
        found = -1
        while L >= 0 and found < 0:
            c = self._cell(self.gas.x[p], L)
            if self.dx[L] >= 2.0 * self.h[p] and c.min() >= 1 and c.max() <= N - 2:
                found = L
            L -= 1
        if found < 0:
            found = 0
        return found

    # ------------------------------------------------------------ kernels
    @ti.func
    def W(self, r, h):
        q = r / h
        w = 0.0
        if q < 2.0:
            t = 1.0 - 0.5 * q
            w = 21.0 / (16.0 * 3.14159265 * h * h * h) * t * t * t * t * (1.0 + 2.0 * q)
        return w

    @ti.func
    def dW(self, r, h):
        """dW/dr"""
        q = r / h
        d = 0.0
        if q < 2.0:
            t = 1.0 - 0.5 * q
            d = 21.0 / (16.0 * 3.14159265 * h * h * h * h) * (-5.0 * q) * t * t * t
        return d

    @ti.func
    def dWdh(self, r, h):
        """dW/dh = -(3 W + r dW/dr) / h"""
        return -(3.0 * self.W(r, h) + r * self.dW(r, h)) / h

    @ti.kernel
    def _mark(self, rho_unit: ti.f32):
        """relevant particles: kinetic-pressure ones and dense free-streaming ones near them;
        first smoothing length from the statistics-cell density where none is set"""
        self.lmin[None] = 1000
        for p in range(self.gas.n[None]):
            self.rel[p] = ti.i8(0); self.gas.kp_ok[p] = ti.i8(0)
            if self.gas.m[p] > 0 and (self.gas.kp[p] > 0.5 or self.gas.rho_p[p] > self.par[3]):
                self.rel[p] = ti.i8(1)
                if self.h[p] <= 0:
                    rh = ti.max(self.gas.rho_p[p], 1e-25) / rho_unit
                    self.h[p] = 0.5 * ti.pow(3.0 * self.par[0] * self.gas.m[p] / (4.0 * 3.14159265 * rh), 1.0 / 3.0)
                L = self._search_level(p)
                self.slev[p] = L
                ti.atomic_min(self.lmin[None], L)

    @ti.kernel
    def _count(self, nc: ti.i32):
        for c in range(nc):
            self.counts[c] = 0; self.cursor[c] = 0
        for p in range(self.gas.n[None]):
            if self.rel[p] == 1:
                for l in range(self.lmin[None], self.gas.lev_leaf[p] + 1):
                    c = self._cell(self.gas.x[p], l)
                    if c.min() >= 0 and c.max() < self.N:
                        ti.atomic_add(self.counts[self._flat(l, c)], 1)

    @ti.kernel
    def _scan(self, nc: ti.i32):
        nb = (nc + SCAN_B - 1) // SCAN_B
        for b in range(nb):
            acc = 0
            for k in range(SCAN_B):
                c = b * SCAN_B + k
                if c < nc:
                    acc += self.counts[c]
            self.blocksum[b] = acc
        ti.loop_config(serialize=True)
        for b in range(1):
            run = 0
            for q in range(nb):
                v = self.blocksum[q]
                self.blocksum[q] = run
                run += v
            self.total[None] = run
        for b in range(nb):
            acc = self.blocksum[b]
            for k in range(SCAN_B):
                c = b * SCAN_B + k
                if c < nc:
                    self.starts[c] = acc
                    acc += self.counts[c]

    @ti.kernel
    def _scatter(self):
        for p in range(self.gas.n[None]):
            if self.rel[p] == 1:
                for l in range(self.lmin[None], self.gas.lev_leaf[p] + 1):
                    c = self._cell(self.gas.x[p], l)
                    if c.min() >= 0 and c.max() < self.N:
                        f = self._flat(l, c)
                        k = self.starts[f] + ti.atomic_add(self.cursor[f], 1)
                        if k < self.cap:
                            self.entries[k] = p

    @ti.kernel
    def _density(self, update: ti.i32, dxl: ti.template()):
        """density and neighbour count with the current h; with update=1 also adjust h
        towards n_ngb neighbours (and choose the search level for the new h)"""
        N = self.N
        for p in range(self.gas.n[None]):
            if self.rel[p] == 1:
                hp = self.h[p]; xp = self.gas.x[p]
                L = self.slev[p]
                c0 = self._cell(xp, L)
                rho = 0.0; n = 0.0; drh = 0.0
                for o in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                    c = c0 + o
                    if c.min() >= 0 and c.max() < N:
                        f = self._flat(L, c)
                        for k in range(self.starts[f], self.starts[f] + self.counts[f]):
                            j = self.entries[k]
                            r = (xp - self.gas.x[j]).norm()
                            if r < 2.0 * hp:
                                rho += self.gas.m[j] * self.W(r, hp); n += 1.0
                                drh += self.gas.m[j] * self.dWdh(r, hp)
                self.rho[p] = rho; self.cnt[p] = n
                # grad-h factor Omega = 1 + h/(3 rho) d rho/dh (Springel & Hernquist 2002):
                # with h tied to the local particle density, the pressure force and the P dV
                # heating must carry 1/Omega.  Where h is held by the floor or the cap it does
                # not follow the density, and Omega = 1
                om = 1.0
                if self.hfix[p] == 0 and rho > 0:
                    om = ti.min(ti.max(1.0 + hp * drh / (3.0 * rho), 0.5), 1.5)
                self.omega[p] = om
                if update == 1:
                    s = ti.pow(self.par[0] / ti.max(n, 1.0), 1.0 / 3.0)
                    s = ti.min(ti.max(s, 0.8), 1.25)
                    hn = hp * s
                    hfl = self.par[4] * dxl[self.gas.lev_leaf[p]]
                    hcp = 0.5 * dxl[self.lmin[None]]
                    self.hfix[p] = ti.i8(0)
                    if hn <= hfl or hn >= hcp:
                        self.hfix[p] = ti.i8(1)
                    hn = ti.max(hn, hfl)                    # floor (time step, clumps)
                    hn = ti.min(hn, hcp)                    # lists start at lmin
                    self.h[p] = hn
                    self.slev[p] = ti.max(self._search_level(p), self.lmin[None])

    @ti.kernel
    def _state(self, rho_unit: ti.f32):
        """P/rho^2, sound speed and neighbour velocity of each relevant particle"""
        for p in range(self.gas.n[None]):
            if self.rel[p] == 1:
                rho = ti.max(self.rho[p], 1e-30)
                s2 = 0.0
                gam = 5.0 / 3.0
                if self.gas.kp[p] > 0.5:
                    s2 = self.gas.w[p].dot(self.gas.w[p]) / 3.0
                    # effective adiabatic index from the particle's own degrees of freedom:
                    # zeta = 3 e / (|w|^2/2) internal ones, gamma = 1 + 2/(3 + zeta)
                    et = 0.5 * self.gas.w[p].dot(self.gas.w[p])
                    if et > 0:
                        gam = 1.0 + 2.0 / (3.0 + 3.0 * ti.max(self.gas.e[p], 0.0) / et)
                    self.vn[p] = self.gas.v[p]; self.gas.vkp[p] = self.gas.v[p]
                    self.gas.rho_k[p] = rho * rho_unit
                else:
                    s2 = self.gas.kmH * ti.max(self.gas.T_p[p], 2.7) * self.gas.npg(self.gas.f2[p], self.gas.fi[p])
                    self.vn[p] = self.gas.ubar[p]; self.gas.vkp[p] = self.gas.ubar[p]
                self.pr[p] = s2 / (rho * self.omega[p])
                self.cs[p] = ti.sqrt(gam * s2)
                # enough neighbours for a pressure estimate; otherwise the particle streams
                # freely (DSMC) until it has (kp_switch)
                if self.cnt[p] >= 0.25 * self.par[0]:
                    self.gas.kp_ok[p] = ti.i8(1)

    @ti.kernel
    def _forces(self):
        N = self.N
        for p in range(self.gas.n[None]):
            self.gas.akp[p] = ti.Vector([0.0, 0.0, 0.0]); self.gas.ekp[p] = 0.0
            if self.gas.kp[p] > 0.5:
                self.gas.gkp[p] = ti.Matrix.zero(ti.f32, 3, 3)
        for i in range(self.gas.n[None]):
            if self.rel[i] == 1:
                hi = self.h[i]; xi = self.gas.x[i]; Pi = self.pr[i]; vi = self.vn[i]
                mi = self.gas.m[i]; kpi = self.gas.kp[i] > 0.5
                L = self.slev[i]
                c0 = self._cell(xi, L)
                ai = ti.Vector([0.0, 0.0, 0.0]); ei = 0.0; vs = 2.0 * self.cs[i]
                for o in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                    c = c0 + o
                    if c.min() >= 0 and c.max() < N:
                        f = self._flat(L, c)
                        for k in range(self.starts[f], self.starts[f] + self.counts[f]):
                            j = self.entries[k]
                            if j != i:
                                d = xi - self.gas.x[j]
                                r = d.norm()
                                if r < 2.0 * hi and r > 0:
                                    mj = self.gas.m[j]
                                    g = self.dW(r, hi) / r * d            # grad_i W(r, h_i)
                                    vij = vi - self.vn[j]
                                    kpj = self.gas.kp[j] > 0.5
                                    if ti.static(KP_ONESIDED):
                                        if kpi:
                                            ai += -mj * Pi * g
                                            ei += mj * Pi * vij.dot(g)
                                        if kpj:
                                            ti.atomic_add(self.gas.akp[j], mi * Pi * g)
                                    else:
                                        # every pair with a kinetic-pressure particle in it acts on
                                        # both (a free-streaming particle at the edge of the region
                                        # is pushed back too); one-sided forces did work on the
                                        # region's surface that nothing paid for
                                        if kpi or kpj:
                                            ai += -mj * Pi * g
                                            ei += mj * Pi * vij.dot(g)
                                            ti.atomic_add(self.gas.akp[j], mi * Pi * g)
                                    # pair viscosity (half from each side's kernel)
                                    vr = vij.dot(d)
                                    vs = ti.max(vs, self.cs[i] + self.cs[j] - 3.0 * ti.min(vr / r, 0.0))
                                    if kpi and kpj and vr < 0:
                                        hb = 0.5 * (hi + self.h[j])
                                        mu = hb * vr / (r * r + 0.01 * hb * hb)
                                        rb = 0.5 * (self.rho[i] + self.rho[j])
                                        PI = (-self.par[1] * 0.5 * (self.cs[i] + self.cs[j]) * mu + self.par[2] * mu * mu) / rb
                                        gh = 0.5 * g
                                        ai += -mj * PI * gh
                                        ti.atomic_add(self.gas.akp[j], mi * PI * gh)
                                        q = PI * vij.dot(gh)              # > 0: heating
                                        ei += 0.5 * mj * q
                                        ti.atomic_add(self.gas.ekp[j], 0.5 * mi * q)
                if kpi or not ti.static(KP_ONESIDED):
                    ti.atomic_add(self.gas.akp[i], ai)
                    ti.atomic_add(self.gas.ekp[i], ei)
                if kpi:
                    self.vsig[i] = vs

    @ti.kernel
    def _smooth_w(self):
        """kernel average of |w|^2 over kinetic-pressure neighbours"""
        N = self.N
        for i in range(self.gas.n[None]):
            self.w2s[i] = -1.0
            if self.rel[i] == 1 and self.gas.kp[i] > 0.5:
                hi = self.h[i]; xi = self.gas.x[i]
                L = self.slev[i]
                c0 = self._cell(xi, L)
                sw = 0.0; s = 0.0
                for o in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                    c = c0 + o
                    if c.min() >= 0 and c.max() < N:
                        f = self._flat(L, c)
                        for k in range(self.starts[f], self.starts[f] + self.counts[f]):
                            j = self.entries[k]
                            if self.gas.kp[j] > 0.5:
                                r = (xi - self.gas.x[j]).norm()
                                if r < 2.0 * hi:
                                    wt = self.gas.m[j] * self.W(r, hi)
                                    sw += wt; s += wt * self.gas.w[j].dot(self.gas.w[j])
                if sw > 0:
                    self.w2s[i] = s / sw

    @ti.kernel
    def _apply_w2s(self):
        for i in range(self.gas.n[None]):
            if self.w2s[i] >= 0:
                w = self.gas.w[i]; w2 = w.dot(w)
                if w2 > 0:
                    self.gas.w[i] = w * ti.sqrt(self.w2s[i] / w2)
                else:
                    self.gas.w[i] = ti.sqrt(self.w2s[i]) * self.gas.iso()

    @ti.kernel
    def _level_dt(self):
        for k in range(self.ML):
            self.dtl[k] = 1e30
        for p in range(self.gas.n[None]):
            if self.gas.kp[p] > 0.5 and self.rel[p] == 1 and self.vsig[p] > 0:
                ti.atomic_min(self.dtl[ti.max(self.gas.lev_leaf[p], 0)], self.h[p] / self.vsig[p])

    def level_dt(self):
        """per level: min over its kinetic-pressure particles of h / v_sig [AU/(km/s)]"""
        self._level_dt()
        return self.dtl.to_numpy()

    @ti.kernel
    def _stats(self) -> ti.types.vector(3, ti.f32):
        s = 0.0; k = 0.0; hmin = 1e30
        for p in range(self.gas.n[None]):
            if self.gas.kp[p] > 0.5:
                s += self.cnt[p]; k += 1.0
                ti.atomic_min(hmin, self.h[p])
        return ti.Vector([s / ti.max(k, 1.0), k, hmin])

    # ------------------------------------------------------------ driver
    def compute(self, levels):
        """pressure forces (gas.akp, (km/s)^2/AU) and heating rates (gas.ekp,
        (km/s)^3/AU) of all kinetic-pressure particles"""
        self.par.from_numpy(np.array([self.n_ngb, self.alpha, self.beta, self.rho_rel, self.h_floor], np.float32))
        self.set_levels(levels)
        self._mark(RHO_UNIT)
        nc = len(levels) * self.N ** 3
        self._count(nc)
        self._scan(nc)
        if self.total[None] > self.cap:
            raise RuntimeError(f"SPH neighbour lists need {self.total[None]} entries, capacity {self.cap}")
        self._scatter()
        for it in range(self.relax_passes):
            self._density(1, self.dx)
        self._density(0, self.dx)
        if self.need_smooth:
            # kinetic-pressure particles inherited from the mesh mode (or a checkpoint of it)
            # carry their own Maxwellian draw of |w|^2 (+-80% from particle to particle);
            # as SPH fluid elements that would be pressure noise.  Once: replace each by its
            # neighbourhood's average and restore the total random energy exactly.
            E0, n0 = self.gas.kp_energy()
            if n0 > 0:
                self._smooth_w(); self._apply_w2s()
                E1, _ = self.gas.kp_energy()
                if E1 > 0:
                    self.gas.kp_scale(float(np.sqrt(E0 / E1)))
            self.need_smooth = False
        self._state(RHO_UNIT)
        self._forces()

    def stats(self):
        s = self._stats().to_numpy()
        return dict(mean_ngb=float(s[0]), n_kp=int(s[1]), h_min=float(s[2]))
