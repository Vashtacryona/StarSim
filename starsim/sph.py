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
Opt-in (--sph-nlist): that search is done once per evaluation into a neighbour list
(radius 2 h x 1.1), which the density passes and the force pass then use; same pairs,
same results up to float round-off (see _nl_build).
Opt-in (--sph-balsara): the pair viscosity is multiplied by the mean of the two
particles' f = |div v| / (|div v| + |curl v| + 1e-4 c_s/h) (Balsara 1995), so that it acts
in compression (shocks) but hardly in shear (a differentially rotating disk); strong compression
(-div v > c_s / 2h) gets the full viscosity, see _bal_store.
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
        # opt-in (--sph-reach K, set before the kernels compile): on the coarsest level the search may span
        # K cells each way, so 2h may reach K cells instead of one (thin outer gas; <= nl_kmax = 4)
        self.reach = 1
        # opt-in (--sph-nlist): neighbour list built once per evaluation (see _nl_build);
        # fields allocated on first use
        self.use_nl = False
        self.nl_K = 320                          # list slots per particle (192: ~1% overflow in the core)
        self.nl_skin = 1.1                       # list radius 2 h x skin (1.2: 612 ms, 1.1: 510 ms per
                                                 # evaluation; 1.05: more fall-backs, no faster)
        self.nl_cap = max(65536, n // 8)         # particles that can hold a list
        self.nl_kmax = 4                         # list build: up to (2k+1)^3 cells of size >= R/k
                                                 # (build 292 / 134 / 92 ms for k <= 2 / 3 / 4)
        self.nl = None
        # opt-in (--sph-balsara): shear switch on the pair viscosity; field made on first use
        self.use_bal = False
        self.bal = None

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

    @ti.func
    def _reach(self, h, L):
        """cells to search on each side of the particle's own on level L: 1 (cells there are >= 2h
        wide), or up to self.reach (--sph-reach) on the coarsest level, where h may exceed that"""
        k = 1
        if ti.static(self.reach > 1):
            k = ti.min(ti.max(ti.cast(ti.ceil(2.0 * h / self.dx[L] * 0.99999), ti.i32), 1), self.reach)
        return k

    @ti.func
    def _search_level_k(self, p, R):
        """for the list build: the finest level containing p whose cells are >= R / k wide
        for k <= nl_kmax, with the (2k+1)^3 block inside the grid.  Returns (level, k);
        level -1 if there is none.  Finer cells with k = 2 scan ~1.7x less volume than
        k = 1 on a level twice as coarse."""
        N = self.N
        L = self.gas.lev_leaf[p]
        found = -1; kf = 1
        while L >= 0 and found < 0:
            c = self._cell(self.gas.x[p], L)
            for kk in ti.static(range(1, self.nl_kmax + 1)):
                if found < 0 and kk * self.dx[L] >= R and c.min() >= kk and c.max() <= N - 1 - kk:
                    found = L; kf = kk
            L -= 1
        return found, kf

    # ------------------------------------------------------------ neighbour list (opt-in)
    # The cell search scans the 27 cells of the finest grid whose cells are >= 2h; cells
    # come in powers of two, so ~1400-3700 candidates are checked per particle for ~64
    # neighbours, and that search was repeated for every density pass and the force pass
    # (86% of the wall time in the first core, NEXT_STEPS.md 2 Dec).  With the list, one
    # search per evaluation collects every j within R = 2 h skin; the passes then loop
    # over the list.  A particle whose h grows past R/2 during the relaxation passes, whose
    # list overflows, or for which no level qualifies, uses the cell search as before.
    # The build itself searches the (2k+1)^3 cells (k = 1 or 2) of the finest level whose
    # cells are >= R/k.  Either way the pairs are exactly those with r < 2 h (any j within
    # R of p lies in that block, which is inside the level's grid, so j is in the level's
    # cell list), so the results equal the cell search up to the order of the float sums.
    def _nl_alloc(self):
        if self.nl is None:
            n = self.gas.n_max
            self.nl = ti.field(ti.i32, self.nl_cap * self.nl_K)
            self.nl_cnt = ti.field(ti.i32, self.nl_cap)
            self.rid = ti.field(ti.i32, n)       # row of p in the list, -1: cell search
            self.Rb = ti.field(ti.f32, n)        # list radius of p
            self.nl_n = ti.field(ti.i32, ())
            self.nl_stat = ti.field(ti.i32, 4)   # list uses, cell-search uses, overflows, no level
            # positions in cell-list order: the build reads them sequentially instead of
            # gathering x[entries[k]] from random places in memory (same values)
            self.xs = ti.Vector.field(3, ti.f32, self.cap)
            # 1 at each relevant particle's own entry in its leaf level's cell list: the
            # build runs over these, so neighbouring GPU threads handle neighbouring
            # particles (they scan the same cells and share the cache)
            self.own = ti.field(ti.i8, self.cap)
            self.usel = ti.field(ti.i8, n)              # this pass: 1 list, 0 cell search

    @ti.kernel
    def _nl_gather_x(self):
        for k in range(ti.min(self.total[None], self.cap)):
            self.xs[k] = self.gas.x[self.entries[k]]
            self.own[k] = ti.i8(0)
        for p in range(self.gas.n[None]):
            if self.rel[p] == 1:
                L = self.gas.lev_leaf[p]
                c = self._cell(self.gas.x[p], L)
                if L >= self.lmin[None] and c.min() >= 0 and c.max() < self.N:
                    f = self._flat(L, c)
                    for k in range(self.starts[f], ti.min(self.starts[f] + self.counts[f], self.cap)):
                        if self.entries[k] == p:
                            self.own[k] = ti.i8(1)

    @ti.kernel
    def _nl_build(self, skin: ti.f32):
        K = ti.static(self.nl_K)
        N = self.N
        for p in range(self.gas.n[None]):
            self.rid[p] = -1
        for k0 in range(ti.min(self.total[None], self.cap)):
            if self.own[k0] == 1:
                p = self.entries[k0]
                R = 2.0 * self.h[p] * skin
                L, kb = self._search_level_k(p, R)
                if L < self.lmin[None]:
                    ti.atomic_add(self.nl_stat[3], 1)
                else:
                    row = ti.atomic_add(self.nl_n[None], 1)
                    if row < self.nl_cap:
                        xp = self.gas.x[p]
                        c0 = self._cell(xp, L)
                        base = row * K
                        cnt = 0
                        for ox in range(-kb, kb + 1):
                            for oy in range(-kb, kb + 1):
                                for oz in range(-kb, kb + 1):
                                    c = c0 + ti.Vector([ox, oy, oz])
                                    if c.min() >= 0 and c.max() < N:
                                        f = self._flat(L, c)
                                        for k in range(self.starts[f], self.starts[f] + self.counts[f]):
                                            if (xp - self.xs[k]).norm() < R:
                                                if cnt < K:
                                                    self.nl[base + cnt] = self.entries[k]
                                                cnt += 1
                        if cnt <= K:
                            self.rid[p] = row; self.nl_cnt[row] = cnt; self.Rb[p] = R
                        else:
                            ti.atomic_add(self.nl_stat[2], 1)

    @ti.func
    def _use_list(self, p, hp):
        u = 0
        if self.rid[p] >= 0 and 2.0 * hp <= self.Rb[p]:
            u = 1
        return u

    def nl_stats(self):
        """list uses, cell-search uses (per pass, summed), overflows, particles without a level"""
        if self.nl is None:
            return None
        s = self.nl_stat.to_numpy()
        return dict(list=int(s[0]), cell_search=int(s[1]), overflow=int(s[2]), no_level=int(s[3]))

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
    def spin_cells(self):
        """--kp-spin on: cell[] = statistics cell for this step's newcomers, -1 for all others (the collision
        cells are kept in slev, which the next compute() sets anew)"""
        for p in range(self.gas.n[None]):
            self.slev[p] = self.gas.cell[p]
            self.gas.cell[p] = -1
            if self.gas.kp_sw[p] == 1:
                L = self.gas.lev_stat[p]; c = self._cell(self.gas.x[p], L)
                if c.min() >= 0 and c.max() < self.N:
                    self.gas.cell[p] = self._flat(L, c)

    @ti.kernel
    def spin_cells_back(self):
        for p in range(self.gas.n[None]):
            self.gas.cell[p] = self.slev[p]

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
    def _density(self, update: ti.i32, dxl: ti.template(), nl: ti.template()):
        """density and neighbour count with the current h; with update=1 also adjust h
        towards n_ngb neighbours (and choose the search level for the new h).
        nl = 1: particles with a valid neighbour list are done from the list, in list-row
        (spatial) order; the others by the cell search (see _nl_build)"""
        N = self.N
        if ti.static(nl == 1):
            # which particles use their list in this pass: fixed before any h changes
            for p in range(self.gas.n[None]):
                self.usel[p] = ti.i8(0)
                if self.rel[p] == 1:
                    u = self._use_list(p, self.h[p])
                    self.usel[p] = ti.i8(u)
                    ti.atomic_add(self.nl_stat[1 - u], 1)
            for p in range(self.gas.n[None]):
                # (looping over list rows in their spatial order instead was not faster:
                # 51 vs 44 ms per pass, NEXT_STEPS 2 Dec)
                if self.usel[p] == 1:
                    row = self.rid[p]
                    hp = self.h[p]; xp = self.gas.x[p]
                    rho = 0.0; n = 0.0; drh = 0.0
                    base = row * ti.static(self.nl_K)
                    for k in range(self.nl_cnt[row]):
                        j = self.nl[base + k]
                        r = (xp - self.gas.x[j]).norm()
                        if r < 2.0 * hp:
                            rho += self.gas.m[j] * self.W(r, hp); n += 1.0
                            drh += self.gas.m[j] * self.dWdh(r, hp)
                    self._dens_store(p, hp, rho, n, drh, update, dxl)
        for p in range(self.gas.n[None]):
            cs_here = self.rel[p] == 1
            if ti.static(nl == 1):
                cs_here = cs_here and self.usel[p] == 0
            if cs_here:
                hp = self.h[p]; xp = self.gas.x[p]
                L = self.slev[p]
                c0 = self._cell(xp, L)
                rho = 0.0; n = 0.0; drh = 0.0
                kr = self._reach(hp, L); nk = 2 * kr + 1
                for io in range(nk * nk * nk):
                    c = c0 + ti.Vector([io // (nk * nk) - kr, (io // nk) % nk - kr, io % nk - kr])
                    if c.min() >= 0 and c.max() < N:
                        f = self._flat(L, c)
                        for k in range(self.starts[f], self.starts[f] + self.counts[f]):
                            j = self.entries[k]
                            r = (xp - self.gas.x[j]).norm()
                            if r < 2.0 * hp:
                                rho += self.gas.m[j] * self.W(r, hp); n += 1.0
                                drh += self.gas.m[j] * self.dWdh(r, hp)
                self._dens_store(p, hp, rho, n, drh, update, dxl)

    @ti.func
    def _dens_store(self, p, hp, rho, n, drh, update, dxl: ti.template()):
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
            hcp = 0.5 * ti.static(float(self.reach)) * dxl[self.lmin[None]]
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

    @ti.func
    def _fpair(self, i, j, xi, hi, Pi, vi, mi, kpi, bal: ti.template()):
        """one pair of the force pass seen from i (same as the cell-search loop body in
        _forces): returns (a_i x, y, z, e_i, signal-speed candidate); the reaction on j is
        added here"""
        out = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0])
        if j != i:
            d = xi - self.gas.x[j]
            r = d.norm()
            if r < 2.0 * hi and r > 0:
                mj = self.gas.m[j]
                g = self.dW(r, hi) / r * d
                vij = vi - self.vn[j]
                kpj = self.gas.kp[j] > 0.5
                ai = ti.Vector([0.0, 0.0, 0.0]); ei = 0.0
                if ti.static(KP_ONESIDED):
                    if kpi:
                        ai += -mj * Pi * g
                        ei += mj * Pi * vij.dot(g)
                    if kpj:
                        ti.atomic_add(self.gas.akp[j], mi * Pi * g)
                else:
                    if kpi or kpj:
                        ai += -mj * Pi * g
                        ei += mj * Pi * vij.dot(g)
                        ti.atomic_add(self.gas.akp[j], mi * Pi * g)
                vr = vij.dot(d)
                vsc = self.cs[i] + self.cs[j] - 3.0 * ti.min(vr / r, 0.0)
                if kpi and kpj and vr < 0:
                    hb = 0.5 * (hi + self.h[j])
                    mu = hb * vr / (r * r + 0.01 * hb * hb)
                    rb = 0.5 * (self.rho[i] + self.rho[j])
                    PI = (-self.par[1] * 0.5 * (self.cs[i] + self.cs[j]) * mu + self.par[2] * mu * mu) / rb
                    if ti.static(bal == 1):
                        PI *= 0.5 * (self.bal[i] + self.bal[j])
                    gh = 0.5 * g
                    ai += -mj * PI * gh
                    ti.atomic_add(self.gas.akp[j], mi * PI * gh)
                    q = PI * vij.dot(gh)
                    ei += 0.5 * mj * q
                    ti.atomic_add(self.gas.ekp[j], 0.5 * mi * q)
                out = ti.Vector([ai[0], ai[1], ai[2], ei, vsc])
        return out

    @ti.func
    def _grad_pair(self, i, j, hi):
        """one neighbour's share of D = sum m_j (v_j - v_i) grad W and M = sum m_j (x_j - x_i) grad W"""
        D = ti.Matrix.zero(ti.f32, 3, 3); M = ti.Matrix.zero(ti.f32, 3, 3)
        if j != i:
            d = self.gas.x[i] - self.gas.x[j]
            r = d.norm()
            if r < 2.0 * hi and r > 0:
                g = self.gas.m[j] * self.dW(r, hi) / r * d
                D = (self.vn[j] - self.vn[i]).outer_product(g)
                M = -d.outer_product(g)
        return D, M

    @ti.func
    def _bal_store(self, i, D, M):
        """Balsara factor from the neighbour sums.  grad v = D M^-1 is exact for any linear flow
        (uniform shear, solid rotation) whatever the particle positions; the plain D / rho would
        see a false divergence in shear.  Too one-sided a neighbourhood: plain D / rho."""
        ri = 1.0 / ti.max(self.rho[i], 1e-30)
        D = D * ri; M = M * ri                          # M ~ unit matrix
        G = D
        if M.determinant() > 0.05:
            G = D @ M.inverse()
        dv = G[0, 0] + G[1, 1] + G[2, 2]
        div = ti.abs(dv)
        curl = ti.Vector([G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]]).norm()
        f = div / (div + curl + 1e-4 * self.cs[i] / self.h[i] + 1e-30)
        # shocks keep the full viscosity: f rises to 1 where the gas closes in at 1/2 c_s or more per
        # smoothing length (Balsara's f alone left the particle disorder behind a Mach 7 shock
        # undamped: shocked gas 18% too cool, t_balsara.py C)
        f = ti.max(f, ti.min(-2.0 * dv * self.h[i] / ti.max(self.cs[i], 1e-30), 1.0))
        if self.cnt[i] < 0.25 * self.par[0]:            # too few neighbours for a gradient (same limit as
            f = 1.0                                     # kp_ok): keep the full viscosity
        self.bal[i] = f

    @ti.kernel
    def _balsara(self, nl: ti.template()):
        """--sph-balsara: f = |div v| / (|div v| + |curl v| + 1e-4 c_s/h) of each relevant particle.
        Each particle writes only its own value (no atomics)."""
        N = self.N
        for i in range(self.gas.n[None]):
            self.bal[i] = 1.0
        if ti.static(nl == 1):
            for i in range(self.gas.n[None]):
                if self.rel[i] == 1 and self._use_list(i, self.h[i]) == 1:
                    row = self.rid[i]; hi = self.h[i]
                    D = ti.Matrix.zero(ti.f32, 3, 3); M = ti.Matrix.zero(ti.f32, 3, 3)
                    base = row * ti.static(self.nl_K)
                    for k in range(self.nl_cnt[row]):
                        d_, m_ = self._grad_pair(i, self.nl[base + k], hi)
                        D += d_; M += m_
                    self._bal_store(i, D, M)
        for i in range(self.gas.n[None]):
            cs_here = self.rel[i] == 1
            if ti.static(nl == 1):
                cs_here = cs_here and self._use_list(i, self.h[i]) == 0
            if cs_here:
                hi = self.h[i]; L = self.slev[i]
                c0 = self._cell(self.gas.x[i], L)
                D = ti.Matrix.zero(ti.f32, 3, 3); M = ti.Matrix.zero(ti.f32, 3, 3)
                kr = self._reach(hi, L); nk = 2 * kr + 1
                for io in range(nk * nk * nk):
                    c = c0 + ti.Vector([io // (nk * nk) - kr, (io // nk) % nk - kr, io % nk - kr])
                    if c.min() >= 0 and c.max() < N:
                        f = self._flat(L, c)
                        for k in range(self.starts[f], self.starts[f] + self.counts[f]):
                            d_, m_ = self._grad_pair(i, self.entries[k], hi)
                            D += d_; M += m_
                self._bal_store(i, D, M)

    @ti.kernel
    def _forces(self, nl: ti.template(), bal: ti.template()):
        N = self.N
        for p in range(self.gas.n[None]):
            self.gas.akp[p] = ti.Vector([0.0, 0.0, 0.0]); self.gas.ekp[p] = 0.0
            if self.gas.kp[p] > 0.5:
                self.gas.gkp[p] = ti.Matrix.zero(ti.f32, 3, 3)
        if ti.static(nl == 1):
            for i in range(self.gas.n[None]):
                self.usel[i] = ti.i8(0)
                if self.rel[i] == 1:
                    self.usel[i] = ti.i8(self._use_list(i, self.h[i]))
            for i in range(self.gas.n[None]):
                if self.usel[i] == 1:
                    row = self.rid[i]
                    hi = self.h[i]; xi = self.gas.x[i]; Pi = self.pr[i]; vi = self.vn[i]
                    mi = self.gas.m[i]; kpi = self.gas.kp[i] > 0.5
                    ai = ti.Vector([0.0, 0.0, 0.0]); ei = 0.0; vs = 2.0 * self.cs[i]
                    base = row * ti.static(self.nl_K)
                    for k in range(self.nl_cnt[row]):
                        o5 = self._fpair(i, self.nl[base + k], xi, hi, Pi, vi, mi, kpi, bal)
                        ai += ti.Vector([o5[0], o5[1], o5[2]]); ei += o5[3]
                        vs = ti.max(vs, o5[4])
                    if kpi or not ti.static(KP_ONESIDED):
                        ti.atomic_add(self.gas.akp[i], ai)
                        ti.atomic_add(self.gas.ekp[i], ei)
                    if kpi:
                        self.vsig[i] = vs
        for i in range(self.gas.n[None]):
            cs_here = self.rel[i] == 1
            if ti.static(nl == 1):
                cs_here = cs_here and self.usel[i] == 0
            if cs_here:
                hi = self.h[i]; xi = self.gas.x[i]; Pi = self.pr[i]; vi = self.vn[i]
                mi = self.gas.m[i]; kpi = self.gas.kp[i] > 0.5
                L = self.slev[i]
                c0 = self._cell(xi, L)
                ai = ti.Vector([0.0, 0.0, 0.0]); ei = 0.0; vs = 2.0 * self.cs[i]
                kr = self._reach(hi, L); nk = 2 * kr + 1
                for io in range(nk * nk * nk):
                    c = c0 + ti.Vector([io // (nk * nk) - kr, (io // nk) % nk - kr, io % nk - kr])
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
                                        if ti.static(bal == 1):
                                            PI *= 0.5 * (self.bal[i] + self.bal[j])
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
                kr = self._reach(hi, L); nk = 2 * kr + 1
                for io in range(nk * nk * nk):
                    c = c0 + ti.Vector([io // (nk * nk) - kr, (io // nk) % nk - kr, io % nk - kr])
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
        nl = 1 if self.use_nl else 0
        if nl:
            self._nl_alloc()
            self.nl_n[None] = 0
            self.nl_stat.fill(0)
            self._nl_gather_x()
            self._nl_build(self.nl_skin)
        for it in range(self.relax_passes):
            self._density(1, self.dx, nl)
        self._density(0, self.dx, nl)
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
        if self.use_bal:
            if self.bal is None:
                self.bal = ti.field(ti.f32, self.gas.n_max)
            self._balsara(nl)
        self._forces(nl, 1 if self.use_bal else 0)

    def stats(self):
        s = self._stats().to_numpy()
        return dict(mean_ngb=float(s[0]), n_kp=int(s[1]), h_min=float(s[2]))
