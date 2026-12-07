"""Mesh levels: particle -> cell statistics, heating/cooling, implicit
flux-limited-diffusion radiation and the pieces of nested self-gravity.

Levels are nested boxes, each with the same number of cells N^3 and half the
size of its parent, aligned with the parent's cells (see hierarchy.py).

Every particle has two level labels:
  lev_leaf  finest level whose box contains it: gravity kick and radiation
            exchange use that level's cell (the cells nobody finer covers)
  lev_stat  finest level whose cell holds enough particles for good statistics:
            collisions, temperature and heating/cooling use that cell
Each particle belongs to exactly one cell of each kind, so every energy
exchange is applied to exactly the particles it was computed for and the
tallies are exact.

Units at the interface: positions AU, velocities km/s, time yr; kernels convert
to cgs where physical rates are needed.  Energy tallies are kept in 1e40 erg.
"""
import numpy as np
import taichi as ti
import os as _os
KP_OLD_DKX = _os.environ.get('KP_OLD_DKX') == '1'   # test switch: previous kick bookkeeping
KS_TT, KS_TU = 65536, 256      # --kick-sums tree: threads in pass 1, threads of the finishing block
from .constants import (AU, yr, M_sun, k_B, m_H, c, a_rad, G, CodeUnits, X_DEF, Y_DEF, Z_DEF, eV)

try:                                  # GPU FFTs if cupy *and its cuFFT library* work
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        import cupy as _cp
        _cp.fft.rfftn(_cp.zeros((4, 4, 4), _cp.float32))
except Exception as _e:
    if "_cp" in globals() and _cp is not None:
        print(f"note: cupy is installed but its FFT library could not be loaded ({type(_e).__name__}); "
              "gravity FFTs will run on the CPU.  Fix: pip install \"cupy-cuda12x[ctk]\"")
    _cp = None
try:
    import scipy.fft as _sfft
except Exception:
    _sfft = None

KMS = 1e5                    # cm/s per km/s
RAD_SOLVER = "jacobi"        # radiation CG preconditioner: "jacobi" (fewest GPU jobs) or "mg" (fewest iterations)
USE_MG = True
RAD_FP = ti.f32              # radiation solver precision (f64 is ~30x slower on GeForce cards)
KMS2 = 1e10
AU_YR_PER_KMS = KMS * yr / AU     # AU/yr per km/s  (0.2109)


def fft_green(gr):
    if _cp is not None:
        return _cp.fft.rfftn(_cp.asarray(gr, dtype=_cp.float32))
    if _sfft is not None:
        return _sfft.rfftn(gr.astype(np.float32), workers=-1)
    return np.fft.rfftn(gr)


def fft_conv(rho, green, N):
    """isolated convolution of an N^3 mass grid with a 2N-periodic Green function"""
    if _cp is not None:
        pad = _cp.zeros((2 * N,) * 3, _cp.float32); pad[:N, :N, :N] = _cp.asarray(rho)
        return _cp.asnumpy(_cp.fft.irfftn(_cp.fft.rfftn(pad) * green, s=pad.shape)[:N, :N, :N])
    pad = np.zeros((2 * N,) * 3, np.float32); pad[:N, :N, :N] = rho
    if _sfft is not None:
        return _sfft.irfftn(_sfft.rfftn(pad, workers=-1) * green, s=pad.shape, workers=-1)[:N, :N, :N]
    return np.fft.irfftn(np.fft.rfftn(pad) * green, s=pad.shape)[:N, :N, :N]


def fft_conv_x(rhox, green, N):
    """as fft_conv, for an (N+2)^3 mass grid with one ghost layer on each side (cell i at
    index i+1: clouds that overhang the box by up to one cell).  The ghost layers go to
    padding indices -1 = 2N-1 and N; with sources at -1..N and targets at 0..N-1 every
    separation lies in [-N, N], which the 2N-periodic Green function holds exactly (+-N
    share the index N and the same distance), so the result is still isolated."""
    pad = np.zeros((2 * N,) * 3, np.float32); pad[:N + 2, :N + 2, :N + 2] = rhox
    pad = np.roll(pad, (-1, -1, -1), axis=(0, 1, 2))
    if _cp is not None:
        pg = _cp.asarray(pad)
        return _cp.asnumpy(_cp.fft.irfftn(_cp.fft.rfftn(pg) * green, s=pad.shape)[:N, :N, :N])
    if _sfft is not None:
        return _sfft.irfftn(_sfft.rfftn(pad, workers=-1) * green, s=pad.shape, workers=-1)[:N, :N, :N]
    return np.fft.irfftn(np.fft.rfftn(pad) * green, s=pad.shape)[:N, :N, :N]


def fft_conv_g(rhox, green, N):
    """--grav-levels sum: potential on (N+4)^3 cells -2..N+1 (index = cell + 2) of an (N+2)^3
    mass grid on cells -1..N (index = cell + 1), with a (2N+8)-periodic Green function
    (Mesh.green_g).  Separations reach N+2 < (2N+8)/2: isolated, and every cell a CIC read
    or a centred difference at a particle inside the box touches is a true potential value
    (ghost cells included), so reads are the exact transpose of deposits."""
    P = 2 * N + 8
    pad = np.zeros((P,) * 3, np.float32); pad[1:N + 3, 1:N + 3, 1:N + 3] = rhox
    if _cp is not None:
        pg = _cp.asarray(pad)
        return _cp.asnumpy(_cp.fft.irfftn(_cp.fft.rfftn(pg) * green, s=pad.shape)[:N + 4, :N + 4, :N + 4])
    if _sfft is not None:
        return _sfft.irfftn(_sfft.rfftn(pad, workers=-1) * green, s=pad.shape, workers=-1)[:N + 4, :N + 4, :N + 4]
    return np.fft.irfftn(np.fft.rfftn(pad) * green, s=pad.shape)[:N + 4, :N + 4, :N + 4]


@ti.data_oriented
class Mesh:
    def __init__(self, gas, N=64, L=2.0e4, center=(0.0, 0.0, 0.0), level=0, parent=None,
                 X=X_DEF, Y=Y_DEF, Z=Z_DEF, zeta_cr=3e-17, Q_cr=10.0,
                 line_alpha=4e-24, radiation=True, gravity=True, T_bg=2.725, n_min=8):
        self.gas = gas
        self.N, self.L = N, float(L)             # cells per side, box size [AU]
        self.level, self.parent = level, parent
        self.center = np.array(center, float)
        self.lo_np = self.center - self.L / 2
        self.lo_f = ti.Vector.field(3, ti.f32, ())           # box corner [AU]; a field so boxes can move
        self.lo_f[None] = [float(v) for v in self.lo_np]
        self.dx = self.L / N                      # AU
        self.dx_cm = self.dx * AU
        self.V_cm3 = self.dx_cm ** 3
        self.rho_fac = M_sun / self.V_cm3          # g/cm^3 per M_sun in a cell (fits in f32)
        self.VF = self.V_cm3 / 1e40
        self.AF = self.dx_cm ** 2 / 1e40
        self.X, self.Y, self.Z = X, Y, Z
        self.zeta_cr, self.Q_cr, self.line_alpha = zeta_cr, Q_cr, line_alpha
        self.gd_scale = 1.0                          # gas-dust coupling strength (0: off, for tests)
        self.rad_on, self.grav_on = radiation, gravity
        self.E_bg = a_rad * T_bg ** 4
        self.n_min = n_min
        sh = (N, N, N)
        f = lambda: ti.field(ti.f32, sh)
        # geometric deposit: every particle inside the box (gravity, radiation)
        self.m, self.mv2, self.mimu, self.me = f(), f(), f(), f()
        self.mv = ti.Vector.field(3, ti.f32, sh)
        self.cnt = ti.field(ti.i32, sh)
        self.rho, self.T, self.s2 = f(), f(), f()
        self.mT = f()                                # sum of m * (statistics-cell temperature) per cell
        self.Tstar = f()                             # gas temperature the coupling is linearised about (Newton)
        self.newton_change = ti.field(ti.f32, ())
        self.qc = f()                                # radiation -> gas energy per cell this solve [1e40 erg]
        self.sq = f()                                # radiation -> gas energy per statistics cell [1e40 erg]
        self.vbar = ti.Vector.field(3, ti.f32, sh)
        # statistics deposit: particles whose lev_stat is this level
        self.sm, self.smv2, self.smimu, self.sme = f(), f(), f(), f()
        self.smv = ti.Vector.field(3, ti.f32, sh)
        self.srho, self.sT, self.ss2, self.Td = f(), f(), f(), f()
        self.svbar = ti.Vector.field(3, ti.f32, sh)
        self.sgd = f()                               # energy to radiation per stats cell [erg/cm^3]
        self.covered = ti.field(ti.i32, sh)          # 1 if a finer level covers this cell
        # radiation: 64-bit, because the field spans many decades (hot core vs CMB)
        # and 32-bit conjugate gradients leave negative undershoots far from the core
        d = lambda: ti.field(RAD_FP, sh)
        self.E, self.E0, self.Dc, self.rhs, self.cg_x = d(), d(), d(), d(), d()
        # the default solver's work arrays (diag, cg_r, cg_p, cg_Ap, cg_z) are made on first use by
        # ensure_cg (8 Dec): with --fast-radiation they are never used (~100 MB at 20 levels)
        self._cg_shape, self._cg_ok = sh, False
        self.kP, self.fleck, self.Tg4 = d(), d(), d()
        self.emis = d()                              # emission put into the solve this step [erg/cm^3]
        self.Eadd = f()                              # reflux energy from the child [erg/cm^3]
        self.dt_last = 0.0
        # gravity
        self.rhoc = ti.field(ti.f32, sh)          # CIC density [M_sun/AU^3]
        self.phi = ti.field(ti.f32, sh)
        if getattr(gas, 'grav_sum', False):
            # --grav-levels sum: potentials with two ghost layers (cells -2..N+1): phb of all
            # particles in this box (read by this level's leaf particles), phs of the
            # particles whose leaf is exactly this level (read by all finer particles)
            self.acc = None
            self.phb = ti.field(ti.f32, (N + 4,) * 3)
            self.phs = ti.field(ti.f32, (N + 4,) * 3)
        else:
            self.acc = ti.Vector.field(3, ti.f32, sh)
        self.red = ti.field(ti.f32, 6)              # reductions: rho_max, T_max, v2_max, T@peak, Td@peak, peak cell
        self.reds = ti.field(ti.f32, 4)             # block-smoothed peak: rho, T, Td, mass
        # kinetic-pressure mode: CIC sums of mass, momentum and second moments of all
        # particles, and from them -div(Pi)/rho and the flow's velocity gradient
        self.pmc = ti.field(ti.f32, (N, N, N))
        self.ppc = ti.Vector.field(3, ti.f32, (N, N, N))
        self.pqc = ti.Vector.field(6, ti.f32, (N, N, N))
        self.akc = ti.Vector.field(3, ti.f32, (N, N, N))
        self.guc = ti.Matrix.field(3, 3, ti.f32, (N, N, N))
        self.ekc = ti.field(ti.f32, (N, N, N))      # -div(Pi.u)/rho: specific energy change rate [(km/s)^3/AU]
        # kinetic-pressure mesh scheme 1 (opt-in): CIC particle count per cell, and whether a cell's
        # pressure force is trustworthy (enough particles in it and in its 6 neighbours)
        self.pcn = ti.field(ti.f32, (N, N, N))
        self.kok = ti.field(ti.i8, (N, N, N))
        self.kp_scheme = 0
        self.kp_nmin = 8.0
        self.redl = ti.field(ti.f32, 4)             # own (uncovered) part: rho_max, T_max, v2_max, max(|v_cell| + c_s)
        self.tally = ti.field(ti.f64, 8)          # 0 CR in, 1 line out, 2 rad escaped, 3 gas->rad, 5 mass out
        self.E.fill(self.E_bg)
        self.Td.fill(10.0)
        self._green = None
        from .mg import Multigrid
        self.mg = Multigrid(N, fp=RAD_FP) if (radiation and RAD_SOLVER == "mg") else None
        self.bc_vac = ti.field(ti.i32, ())     # 1: outflow (vacuum + background) boundary, 0: values from the parent
        self.bc_vac[None] = 1 if level == 0 else 0
        self.cgs = ti.field(ti.f64, 8)       # device-side CG scalars: rz, pAp, rr, rz_new, rr_last

    def move_to(self, center):
        """re-position this box (used to keep nested boxes on a drifting core)"""
        self.center = np.array(center, float)
        self.lo_np = self.center - self.L / 2
        self.lo_f[None] = [float(v) for v in self.lo_np]

    # ----------------------------------------------------- GPU-side reductions
    @ti.kernel
    def _stats1(self):
        for k in range(6):
            self.red[k] = 0.0
        for I in ti.grouped(self.rho):
            if self.cnt[I] >= self.n_min:
                ti.atomic_max(self.red[0], self.rho[I]); ti.atomic_max(self.red[1], self.T[I])
        for p in range(self.gas.n[None]):
            if self.gas.lev_leaf[p] == self.level and self.gas.m[p] > 0:
                ti.atomic_max(self.red[2], self.gas.v[p].dot(self.gas.v[p]))

    @ti.kernel
    def _stats2(self):
        for I in ti.grouped(self.rho):
            if self.cnt[I] >= self.n_min and self.rho[I] == self.red[0] and self.red[0] > 0:
                self.red[3] = self.T[I]; self.red[4] = self.Td[I]

    @ti.kernel
    def _speak1(self, cmin: ti.i32):
        for k in range(4):
            self.reds[k] = 0.0
        for I in ti.grouped(self.rho):
            if I[0] < self.N - 1 and I[1] < self.N - 1 and I[2] < self.N - 1:
                M = 0.0; C = 0
                for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                    M += self.m[I + d]; C += self.cnt[I + d]
                if C >= cmin:
                    ti.atomic_max(self.reds[0], M * self.rho_fac / 8.0)

    @ti.kernel
    def _speak2(self, cmin: ti.i32):
        for I in ti.grouped(self.rho):
            if I[0] < self.N - 1 and I[1] < self.N - 1 and I[2] < self.N - 1:
                M = 0.0; C = 0; MT = 0.0; MTd = 0.0
                for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                    M += self.m[I + d]; C += self.cnt[I + d]
                    MT += self.mT[I + d]; MTd += self.m[I + d] * self.Td[I + d]
                if C >= cmin and M > 0 and M * self.rho_fac / 8.0 >= 0.99999 * self.reds[0]:
                    self.reds[1] = MT / M; self.reds[2] = MTd / M; self.reds[3] = M

    def smooth_peak(self, cmin=64):
        """density peak averaged over 2x2x2-cell blocks holding at least cmin
        particles, with the mass-weighted temperature and dust temperature there.
        Steadier than the single densest cell, whose few particles make it noisy."""
        self._speak1(cmin); self._speak2(cmin)
        r = self.reds.to_numpy()
        return float(r[0]), float(r[1]), float(r[2])

    @ti.kernel
    def _lstats(self):
        for k in range(4):
            self.redl[k] = 0.0
        # the gas's own signal speed: bulk speed of each own cell with >= 4 particles plus
        # its sound speed (a few fast particles do not set it, unlike the fastest particle)
        for I in ti.grouped(self.m):
            if self.covered[I] == 0 and self.cnt[I] >= 4:
                cs = ti.sqrt(5.0 / 3.0 * 1.380649e-16 * ti.max(self.T[I], 2.7) / (2.33 * 1.6726e-24)) / 1e5
                ti.atomic_max(self.redl[3], self.vbar[I].norm() + cs)
        # each particle's density and temperature from its statistics cell (always
        # well sampled), so the free-fall limit is found even where this level's own
        # cells hold only a few particles each
        for p in range(self.gas.n[None]):
            if self.gas.lev_leaf[p] == self.level and self.gas.m[p] > 0:
                ti.atomic_max(self.redl[0], self.gas.rho_p[p]); ti.atomic_max(self.redl[1], self.gas.T_p[p])
                ti.atomic_max(self.redl[2], self.gas.v[p].dot(self.gas.v[p]))

    def leaf_stats(self, robust=False):
        """(rho_max, T_max, v_max [km/s]) over this level's own cells and particles
        (not those covered by finer levels): what sets this level's time step.
        robust: v_max is the largest cell bulk speed + sound speed instead of the
        fastest particle's speed (then T_max is not needed and returned as 0)"""
        self._lstats()
        r = self.redl.to_numpy()
        self.last_vmax, self.last_vgas = float(np.sqrt(r[2])), float(r[3])
        if robust and r[3] > 0:      # no well-sampled own cell: fall back to the fastest particle
            return float(r[0]), 0.0, float(r[3])
        return float(r[0]), float(r[1]), float(np.sqrt(r[2]))

    def stats(self):
        """(rho_max, T_max, v_max [km/s], T at the density peak, dust T there),
        over cells with at least n_min particles, computed on the GPU"""
        self._stats1(); self._stats2()
        r = self.red.to_numpy()
        return float(r[0]), float(r[1]), float(np.sqrt(r[2])), float(r[3]), float(r[4])

    # --------------------------------------------------------------- geometry
    @ti.func
    def cell_of(self, x):
        u = (x - self.lo_f[None]) / self.dx
        return ti.Vector([ti.cast(ti.floor(u[k]), ti.i32) for k in ti.static(range(3))])

    @ti.func
    def inside(self, c):
        return 0 <= c[0] < self.N and 0 <= c[1] < self.N and 0 <= c[2] < self.N

    @ti.kernel
    def assign_levels(self):
        """called coarse -> fine, so the finest containing level wins"""
        self._k_assign()

    # The bodies of deposit / assign_levels / deposit_stats / cell_stats are ti.funcs so that
    # Hierarchy (--lev-loops) can run all levels' loops in one kernel: the same GPU loops,
    # one call instead of four per level.
    @ti.func
    def _k_assign(self):
        for p in range(self.gas.n[None]):
            if self.gas.m[p] > 0:
                cc = self.cell_of(self.gas.x[p])
                if ti.static(self.level == 0):
                    self.gas.lev_leaf[p] = 0; self.gas.lev_stat[p] = 0
                if self.inside(cc):
                    self.gas.lev_leaf[p] = self.level
                    if self.cnt[cc] >= self.n_min:
                        self.gas.lev_stat[p] = self.level

    # ------------------------------------------------------------ deposits
    @ti.kernel
    def deposit(self):
        self._k_deposit()

    @ti.func
    def _k_deposit(self):
        for I in ti.grouped(self.m):
            self.m[I] = 0; self.mv[I] = ti.Vector([0., 0., 0.]); self.mv2[I] = 0
            self.mimu[I] = 0; self.me[I] = 0; self.rhoc[I] = 0; self.cnt[I] = 0; self.mT[I] = 0
        for p in range(self.gas.n[None]):
            w = self.gas.m[p]
            if w > 0:
                cc = self.cell_of(self.gas.x[p])
                if self.inside(cc):
                    self.m[cc] += w; self.mv[cc] += w * self.gas.v[p]
                    self.mv2[cc] += w * (self.gas.v[p].dot(self.gas.v[p]) + self.gas.w[p].dot(self.gas.w[p]))
                    self.mimu[cc] += w * self.gas.npg(self.gas.f2[p], self.gas.fi[p])
                    self.me[cc] += w * self.gas.e[p]
                    self.mT[cc] += w * self.gas.T_p[p]
                    self.cnt[cc] += 1
                # CIC for gravity
                u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                b = ti.cast(ti.floor(u), ti.i32); fr = u - b
                for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                    cc2 = b + o
                    if self.inside(cc2):
                        wt = 1.0
                        for k in ti.static(range(3)):
                            wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
                        self.rhoc[cc2] += w * wt / (self.dx ** 3)

    @ti.kernel
    def deposit_stats(self):
        self._k_dstats(1)

    @ti.func
    def _k_dstats(self, on):
        """on = 0: nothing (the condition sits inside the loops: a loop inside an if runs serially)"""
        for I in ti.grouped(self.sm):
            if on != 0:
                self.sm[I] = 0; self.smv[I] = ti.Vector([0., 0., 0.]); self.smv2[I] = 0
                self.smimu[I] = 0; self.sme[I] = 0
        for p in range(self.gas.n[None]):
            w = self.gas.m[p]
            if on != 0 and w > 0 and self.gas.lev_stat[p] == self.level:
                cc = self.cell_of(self.gas.x[p])
                if self.inside(cc):
                    self.sm[cc] += w; self.smv[cc] += w * self.gas.v[p]
                    self.smv2[cc] += w * (self.gas.v[p].dot(self.gas.v[p]) + self.gas.w[p].dot(self.gas.w[p]))
                    self.smimu[cc] += w * self.gas.npg(self.gas.f2[p], self.gas.fi[p])
                    self.sme[cc] += w * self.gas.e[p]

    @ti.kernel
    def cell_stats(self):
        self._k_cstats()

    @ti.func
    def _k_cstats(self):
        for I in ti.grouped(self.m):
            for which in ti.static(range(2)):
                M = self.m[I] if ti.static(which == 0) else self.sm[I]
                if M > 0:
                    mv = self.mv[I] if ti.static(which == 0) else self.smv[I]
                    mv2 = self.mv2[I] if ti.static(which == 0) else self.smv2[I]
                    mimu = self.mimu[I] if ti.static(which == 0) else self.smimu[I]
                    vb = mv / M
                    sig2 = ti.max(mv2 / M - vb.dot(vb), 0.0) / 3.0
                    T = ti.max(sig2 / (self.gas.kmH * mimu / M), 2.7)
                    if ti.static(which == 0):
                        # the cell's temperature is its particles' statistics-cell temperature
                        # (mass weighted): a fine cell's own few particles give no temperature
                        self.vbar[I] = vb; self.T[I] = ti.max(self.mT[I] / M, 2.7); self.rho[I] = M * self.rho_fac
                    else:
                        self.svbar[I] = vb; self.sT[I] = T; self.srho[I] = M * self.rho_fac
                else:
                    if ti.static(which == 0):
                        self.vbar[I] = ti.Vector([0., 0., 0.]); self.T[I] = 2.7; self.rho[I] = 0.0
                    else:
                        self.svbar[I] = ti.Vector([0., 0., 0.]); self.sT[I] = 2.7; self.srho[I] = 0.0

    @ti.kernel
    def particle_locals(self, R: ti.types.matrix(3, 3, ti.f32), off: ti.types.vector(3, ti.f32), M: ti.i32):
        """Local density/temperature for collisions, and the collision-cell id.
        Collision cells have this level's cell size but sit on a lattice that is
        randomly rotated and shifted every step: partners in a cubic cell can be
        up to a cell diagonal apart, and a fixed lattice would make the
        collisional (numerical) viscosity stronger along the diagonals and
        imprint the grid on the collapse."""
        self._k_locals(R, off, M, 1)

    @ti.func
    def _k_locals(self, R, off, M, on):
        for p in range(self.gas.n[None]):
            if on != 0 and self.gas.lev_stat[p] == self.level:
                cc = self.cell_of(self.gas.x[p])
                if self.inside(cc) and self.gas.m[p] > 0:
                    self.gas.rho_p[p] = self.srho[cc]; self.gas.T_p[p] = self.sT[cc]
                    self.gas.ubar[p] = self.svbar[cc]
                    ctr = ti.Vector([self.lo_f[None][0] + 0.5 * self.L, self.lo_f[None][1] + 0.5 * self.L, self.lo_f[None][2] + 0.5 * self.L])
                    y = R @ (self.gas.x[p] - ctr) / self.dx + 0.5 * M + off
                    q = ti.Vector([ti.min(ti.max(ti.cast(ti.floor(y[k]), ti.i32), 0), M - 1) for k in ti.static(range(3))])
                    self.gas.cell[p] = ((self.level * M + q[0]) * M + q[1]) * M + q[2]
                    fr = y - ti.cast(q, ti.f32)
                    mk = 0
                    for b in ti.static(range(3)):
                        i0 = ti.min(ti.max(ti.cast(fr[0] * 8.0, ti.i32), 0), 7)
                        i1 = ti.min(ti.max(ti.cast(fr[1] * 8.0, ti.i32), 0), 7)
                        i2 = ti.min(ti.max(ti.cast(fr[2] * 8.0, ti.i32), 0), 7)
                        mk |= (((i0 >> b) & 1) << (3 * b + 2)) | (((i1 >> b) & 1) << (3 * b + 1)) | (((i2 >> b) & 1) << (3 * b))
                    self.gas.subk[p] = mk * 1024 + ti.cast(ti.random(ti.f32) * 1023.0, ti.i32)
                else:
                    self.gas.rho_p[p] = 0.0; self.gas.T_p[p] = 10.0
                    self.gas.cell[p] = -1

    # ------------------------------------------------------- microphysics (cgs)
    @ti.func
    def opac(self, rho, T, planck: ti.template(), dust: ti.template()):
        zr = self.Z / 0.02
        kd = 0.0
        if ti.static(dust):
            # dust (Bell & Lin 1994 style): ice-coated grains 2e-4 T^2 up to ~170 K, ice
            # evaporates, bare silicate grains 0.1 T^0.5 above, all grains gone by ~1500 K
            sw = 1.0 / (1.0 + ti.pow(T / 170.0, 10.0))
            kd = zr * (2e-4 * T * T * sw + 0.1 * ti.sqrt(T) * (1.0 - sw)) / (1.0 + ti.pow(T / 1500.0, 20.0))
        km = (5e-2 if ti.static(planck) else 2e-3) * zr
        if ti.static(not dust):
            # gas-only absorption: below dust sublimation the molecular lines are
            # already counted in the line-cooling term, so the floor only switches
            # on where the grains are gone
            ev = ti.pow(T / 1500.0, 20.0)
            km *= ev / (1.0 + ev)
        lt = ti.log(T)
        kh = ti.exp(ti.min(ti.log(2.5e-31 * zr + 1e-45) + 0.5 * ti.log(ti.max(rho, 1e-30)) + 9.0 * lt, 60.0))
        kk = ti.exp(ti.min(ti.log(4e25 * (1 + self.X) * (self.Z + 0.001)) + ti.log(ti.max(rho, 1e-30)) - 3.5 * lt, 60.0))
        ke = 0.0 if ti.static(planck) else 0.2 * (1 + self.X)
        return kd + km + 1.0 / (1.0 / ti.max(kh, 1e-30) + 1.0 / (kk + ke + 1e-30))

    @ti.func
    def line_cool(self, rho, T):
        n = self.X * rho / m_H * 0.5
        x = n / 1e4
        return self.line_alpha * (self.Z / 0.02) * ti.pow(x, 0.75) * ti.pow(T / 10.0, 2.7) / (1.0 + ti.pow(n / 1e6, 0.75))

    @ti.func
    def cr_heat(self, rho, T):
        n = self.X * rho / m_H * 0.5
        cs2 = k_B * ti.max(T, 3.0) / (2.33 * m_H)
        Sigma = rho * ti.sqrt(3.14159265 * cs2 / (G * ti.max(rho, 1e-30)))
        return self.zeta_cr * self.Q_cr * eV * n * ti.exp(-Sigma / 96.0)

    @ti.func
    def eth_cell(self, M, mv, mv2, me):
        """thermal energy density in a cell [erg/cm^3]: translation about the
        cell mean + rotation/vibration"""
        et = 0.0
        if M > 0:
            et = (0.5 * ti.max(mv2 - mv.dot(mv) / M, 0.0) + me) * self.rho_fac * KMS2
        return et

    @ti.func
    def gd_coef(self, rho, Tg):
        n = self.X * rho / m_H * 0.5
        return self.gd_scale * 2e-33 * n * n * ti.sqrt(ti.max(Tg, 1.0) / 10.0)

    # -------------------------------------------------- heating / cooling step
    @ti.kernel
    def thermal(self, dt_s: ti.f32):
        """CR heating, line cooling, gas-dust coupling on statistics cells.  The
        dust is in radiative equilibrium, so what the gas gives the dust goes to
        the radiation field (handed over per particle via dEr)."""
        for I in ti.grouped(self.sm):
            self.ss2[I] = 1.0; self.sgd[I] = 0.0
            rho = self.srho[I]
            if rho > 0:
                T = self.sT[I]
                eth = self.eth_cell(self.sm[I], self.smv[I], self.smv2[I], self.sme[I])
                Td = ti.max(self.Td[I], 2.7)
                gdc = self.gd_coef(rho, T)
                for _ in range(20):
                    kPd = self.opac(rho, Td, True, True)
                    f = rho * kPd * c * (a_rad * Td ** 4 - self.E[I]) - gdc * (T - Td)
                    df = rho * kPd * c * 4 * a_rad * Td ** 3 + gdc
                    Td = ti.min(ti.max(Td - f / df, 2.7), 2000.0)
                self.Td[I] = Td
                if eth > 0:
                    heat = self.cr_heat(rho, T)
                    cool = self.line_cool(rho, T)
                    gd = gdc * (T - Td)
                    C = eth / T
                    if gdc * dt_s > C:
                        # dense gas: gas and dust share one temperature within a step; their
                        # exchange with the radiation (both ways) is done implicitly in the
                        # radiation solve with the dust opacity included (see fld_setup)
                        gd = 0.0
                        self.Td[I] = T
                    if gd * dt_s > C * (T - Td) and T > Td:      # cannot cool past the dust
                        gd = C * (T - Td) / dt_s
                    if gd < 0:
                        # dust warmer than the gas heats it, drawing on the radiation field.
                        # Allowed only where this statistics cell is also the particles' leaf
                        # cell (not covered by a finer box), so the energy comes from the same
                        # cell's radiation; capped at half of it and at the dust temperature.
                        if self.covered[I] == 1:
                            gd = 0.0
                        else:
                            gd = ti.max(gd, ti.max(C * (T - Td), -0.5 * self.E[I]) / dt_s)
                    raw = (heat - cool - gd) * dt_s
                    # at most -70% / +300% of the thermal energy per step (heating works by
                    # scaling peculiar velocities, so a cell must hold some)
                    net = ti.min(ti.max(raw, -0.7 * eth), 3.0 * eth)
                    r = 1.0
                    if ti.abs(raw) > 0:
                        r = net / raw
                    self.ss2[I] = 1.0 + net / eth
                    ti.atomic_add(self.tally[0], ti.cast(heat * dt_s * r, ti.f64) * self.VF)
                    ti.atomic_add(self.tally[1], ti.cast(cool * dt_s * r, ti.f64) * self.VF)
                    ti.atomic_add(self.tally[3], ti.cast(gd * dt_s * r, ti.f64) * self.VF)
                    if ti.static(self.rad_on):
                        self.sgd[I] = gd * dt_s * r

    @ti.kernel
    def apply_thermal(self):
        for p in range(self.gas.n[None]):
            if self.gas.lev_stat[p] == self.level and self.gas.m[p] > 0:
                cc = self.cell_of(self.gas.x[p])
                if self.inside(cc):
                    s2 = self.ss2[cc]
                    vb = self.svbar[cc]
                    self.gas.v[p] = vb + (self.gas.v[p] - vb) * ti.sqrt(ti.max(s2, 0.0))
                    self.gas.w[p] *= ti.sqrt(ti.max(s2, 0.0))
                    self.gas.e[p] *= s2
                    # (the energy given to radiation, sgd, is spread over the statistics
                    # cell's volume by Hierarchy.spread_dust_emission, not per particle)
                    self.gas.dEr[p] = 0.0

    @ti.kernel
    def absorb_dEr(self, thin: ti.i32):
        """radiation energy from the dust, put into the particles' leaf cells;
        on an optically thin level it escapes straight away (tallied)"""
        for p in range(self.gas.n[None]):
            if self.gas.lev_leaf[p] == self.level and self.gas.m[p] > 0:
                cc = self.cell_of(self.gas.x[p])
                if self.inside(cc):
                    if thin == 1:
                        ti.atomic_add(self.tally[2], ti.cast(self.gas.dEr[p], ti.f64))
                    else:
                        self.E[cc] += self.gas.dEr[p] / self.VF
                self.gas.dEr[p] = 0.0

    @ti.kernel
    def add_spread(self, src: ti.template(), lo_s: ti.types.vector(3, ti.f32), dx_s: ti.f32,
                   N_s: ti.i32, thin: ti.i32):
        """Add the dust emission of a coarser (or the same) level's statistics cells,
        src [erg/cm^3 over the statistics cell], to this level's uncovered cells
        inside them: the emission is spread evenly over the statistics cell's volume
        (all levels' uncovered cells together tile it exactly).  Putting it all in
        the cells that happen to hold its particles would pile the emission of a
        large cell into a few small, nearly empty ones (spurious hot spots)."""
        for I in ti.grouped(self.E):
            if self.covered[I] == 0:
                x = self.lo_f[None] + (ti.cast(I, ti.f32) + 0.5) * self.dx
                J = ti.cast(ti.floor((x - lo_s) / dx_s), ti.i32)
                if 0 <= J[0] < N_s and 0 <= J[1] < N_s and 0 <= J[2] < N_s:
                    v = src[J]
                    if v != 0:
                        if thin == 1:
                            ti.atomic_add(self.tally[2], ti.cast(v, ti.f64) * self.VF)
                        else:
                            self.E[I] += v

    # ------------------------------------- optically thin levels (free streaming)
    @ti.kernel
    def tau_rays(self, ox: ti.f32, oy: ti.f32, oz: ti.f32) -> ti.f32:
        """largest Rosseland optical depth along the six axis rays from the
        origin to this box's edge, counting only cells no finer level covers"""
        self.red[5] = 0.0
        for d in range(6):
            ax = d // 2; sg = 1 - 2 * (d % 2)
            o = ti.Vector([ox, oy, oz])
            cc = self.cell_of(o)
            for k in ti.static(range(3)):
                cc[k] = ti.min(ti.max(cc[k], 0), self.N - 1)
            tau = 0.0
            for s in range(self.N):
                c2 = cc
                c2[ax] = cc[ax] + sg * s
                if 0 <= c2[ax] < self.N:
                    if self.covered[c2] == 0 and self.rho[c2] > 0:
                        tau += self.opac(self.rho[c2], self.T[c2], False, True) * self.rho[c2] * self.dx_cm
            ti.atomic_max(self.red[5], tau)
        return self.red[5]

    @ti.kernel
    def shell_stats(self) -> ti.types.vector(2, ti.f64):
        """mass [M_sun] and mass x combined Rosseland opacity kappa(rho, T) of each
        cell [M_sun cm^2/g], over cells no finer level covers"""
        s = ti.Vector([0.0, 0.0], ti.f64)
        for I in ti.grouped(self.m):
            if self.covered[I] == 0 and self.m[I] > 0:
                k = self.opac(self.rho[I], self.T[I], False, True)
                s += ti.Vector([ti.cast(self.m[I], ti.f64), ti.cast(self.m[I] * k, ti.f64)])
        return s

    @ti.kernel
    def set_thin(self, L40: ti.f32, ox: ti.f32, oy: ti.f32, oz: ti.f32):
        """free-streaming field: background + luminosity L [1e40 erg/s] of the
        optically thick region inside, diluted as 1/(4 pi r^2 c)"""
        for I in ti.grouped(self.E):
            x = self.lo_f[None] + (ti.cast(I, ti.f32) + 0.5) * self.dx
            r = ti.max((x - ti.Vector([ox, oy, oz])).norm(), self.dx) * AU
            self.E[I] = self.E_bg + L40 * 1e40 / (4.0 * 3.14159265 * c) / (r * r)

    @ti.kernel
    def excess_E(self) -> ti.f64:
        """radiation energy above the background in cells no finer level covers [1e40 erg]"""
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.E):
            if self.covered[I] == 0:
                s += ti.cast(self.E[I] - self.E_bg, ti.f64) * self.VF
        return s

    @ti.kernel
    def boundary_flux(self, dt_s: ti.f32, Ep: ti.template(), Np: ti.i32, dxp: ti.f32,
                      lop: ti.types.vector(3, ti.f32)) -> ti.f64:
        """energy that left this box through its faces during the solve
        (Dirichlet boundary from the parent) [1e40 erg]; added to the escape tally"""
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.E):
            for k in ti.static(range(3)):
                for sgn in ti.static((-1, 1)):
                    J = I; J[k] = I[k] + sgn
                    if not (0 <= J[k] < self.N):
                        xg = self.lo_f[None] + (ti.cast(J, ti.f32) + 0.5) * self.dx
                        Eb = self.sample(Ep, Np, dxp, lop, xg)
                        s += ti.cast(dt_s * self.bnd_coef(I) * (self.E[I] - Eb), ti.f64) * self.VF
        ti.atomic_add(self.tally[2], s)
        return s

    # --------------------------------------------------- radiation: implicit FLD
    @ti.kernel
    def fld_setup(self, dt_s: ti.f32, newton: ti.i32):
        """Backward-Euler FLD with gas absorption/emission linearised in T about a
        guess T* (Fleck factor), so stiff coupling stays stable.  newton=0: T* is the
        gas temperature (first pass); later passes re-linearise about the gas
        temperature the previous pass reached (newton_update).  Linearising only
        about the old temperature fails when gas and radiation are far apart (cold
        gas in the light of a hot core): the gas is then credited with absorbing
        hundreds of times its heat content."""
        for I in ti.grouped(self.E):
            if newton == 0:
                self.E0[I] = self.E[I]
            rho = ti.max(self.rho[I], 1e-30)
            T = self.T[I]
            kR = self.opac(rho, T, False, True)
            gr = ti.Vector([0.0, 0.0, 0.0])
            for k in ti.static(range(3)):
                ip = I; im = I
                ip[k] = ti.min(I[k] + 1, self.N - 1); im[k] = ti.max(I[k] - 1, 0)
                gr[k] = (self.E[ip] - self.E[im]) / ((ip[k] - im[k]) * self.dx_cm + 1e-30)
            R = ti.min(gr.norm() / ti.max(rho * kR * ti.max(self.E[I], 1e-30), 1e-35), 1e8)
            lam = (2.0 + R) / (6.0 + 3.0 * R + R * R)          # Levermore-Pomraning limiter
            self.Dc[I] = ti.min(c * lam / ti.max(rho * kR, 1e-30), c * self.dx_cm)
            kP = 0.0
            self.fleck[I] = 1.0
            self.emis[I] = 0.0
            # The gas temperature and heat reservoir seen by the radiation come from the
            # particles' statistics cells (well sampled), not from this mesh cell: on fine
            # levels a cell holds only a few particles, whose spread is no temperature.
            Ts = T                                   # statistics-cell temperature (cell_stats)
            if newton == 0:
                self.Tstar[I] = Ts
            Tx = ti.max(self.Tstar[I], 2.7)          # linearisation point
            Cv = rho * (1.5 * self.gas.kmH * (self.mimu[I] / ti.max(self.m[I], 1e-30))) * KMS2   # erg cm^-3 K^-1
            eth = Cv * Ts
            # (covered cells are not unknowns of the composite solve: the finer level
            # holds their gas and radiation)
            if self.rho[I] > 0 and self.m[I] > 0 and self.covered[I] == 0:
                kP = self.opac(rho, Tx, True, False)
                if self.gd_coef(rho, Ts) * dt_s > eth / Ts:
                    # dust tightly coupled to the gas: gas+dust emit and absorb together,
                    # implicitly (Fleck), so radiation can also heat the gas back
                    kP = self.opac(rho, Tx, True, True)
                b4 = 4 * a_rad * Tx ** 3
                self.fleck[I] = 1.0 / (1.0 + b4 / Cv * c * rho * kP * dt_s)
                # emission linearised about T*: a T*^4 + 4 a T*^3 (T_old - T*); capped before
                # the solve so the gas can always pay for it
                src = ti.max(a_rad * Tx ** 4 + b4 * (Ts - Tx), 0.0)
                self.emis[I] = ti.min(dt_s * self.fleck[I] * c * rho * kP * src, 0.7 * eth)
            T = Ts
            self.kP[I] = kP
            self.Tg4[I] = a_rad * T ** 4

    @ti.func
    def Dface(self, I, J):
        # harmonic mean, written so it cannot overflow in single precision
        return 2.0 / (1.0 / ti.max(self.Dc[I], 1e-30) + 1.0 / ti.max(self.Dc[J], 1e-30))

    @ti.func
    def bnd_coef(self, I):
        """coefficient of the boundary face (vacuum/background for the root,
        Dirichlet from the parent for finer levels)"""
        cf = 0.5 * c / self.dx_cm
        if ti.static(self.level > 0):
            if self.bc_vac[None] == 0:
                cf = 2.0 * self.Dc[I] / self.dx_cm ** 2
        return cf

    @ti.kernel
    def fld_apply_A(self, x: ti.template(), out: ti.template(), dt_s: ti.f32):
        for I in ti.grouped(x):
            rho = ti.max(self.rho[I], 0.0)
            s = (1.0 + dt_s * self.fleck[I] * c * rho * self.kP[I]) * x[I]
            for k in ti.static(range(3)):
                for sgn in ti.static((-1, 1)):
                    J = I; J[k] = I[k] + sgn
                    if 0 <= J[k] < self.N:
                        s += dt_s * self.Dface(I, J) / self.dx_cm ** 2 * (x[I] - x[J])
                    else:
                        s += dt_s * self.bnd_coef(I) * x[I]
            out[I] = s

    @ti.kernel
    def fld_diag(self, dt_s: ti.f32):
        for I in ti.grouped(self.E):
            rho = ti.max(self.rho[I], 0.0)
            a = 1.0 + dt_s * self.fleck[I] * c * rho * self.kP[I]
            for k in ti.static(range(3)):
                for sgn in ti.static((-1, 1)):
                    J = I; J[k] = I[k] + sgn
                    if 0 <= J[k] < self.N:
                        a += dt_s * self.Dface(I, J) / self.dx_cm ** 2
                    else:
                        a += dt_s * self.bnd_coef(I)
            self.diag[I] = a

    @ti.func
    def sample(self, F: ti.template(), Np: ti.i32, dxp: ti.f32, lop, x):
        """trilinear sample of a cell-centred parent field F at position x [AU]"""
        u = (x - lop) / dxp - 0.5
        b = ti.cast(ti.floor(u), ti.i32); fr = u - b
        s = 0.0
        for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
            cc = ti.max(ti.min(b + o, Np - 1), 0)
            wt = 1.0
            for k in ti.static(range(3)):
                wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
            s += wt * F[cc]
        return s

    @ti.kernel
    def fld_rhs(self, dt_s: ti.f32, Ep: ti.template(), Np: ti.i32, dxp: ti.f32, lop: ti.types.vector(3, ti.f32)):
        for I in ti.grouped(self.E):
            rho = ti.max(self.rho[I], 0.0)
            r = self.E0[I] + self.emis[I]
            for k in ti.static(range(3)):
                for sgn in ti.static((-1, 1)):
                    J = I; J[k] = I[k] + sgn
                    if not (0 <= J[k] < self.N):
                        Eb = self.E_bg
                        if ti.static(self.level > 0):
                            if self.bc_vac[None] == 0:
                                xg = self.lo_f[None] + (ti.cast(J, ti.f32) + 0.5) * self.dx
                                Eb = self.sample(Ep, Np, dxp, lop, xg)
                        r += dt_s * self.bnd_coef(I) * Eb
            self.rhs[I] = r

    @ti.kernel
    def precond(self, r: ti.template(), z: ti.template()):
        for I in ti.grouped(r):
            z[I] = r[I] / self.diag[I]

    @ti.kernel
    def dot(self, a: ti.template(), b: ti.template()) -> ti.f64:
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(a):
            s += ti.cast(a[I], ti.f64) * ti.cast(b[I], ti.f64)
        return s

    @ti.kernel
    def axpy(self, y: ti.template(), a: ti.f64, x: ti.template()):
        for I in ti.grouped(y):
            y[I] += a * x[I]

    @ti.kernel
    def xpay(self, x: ti.template(), a: ti.f64, y: ti.template()):   # y = x + a*y
        for I in ti.grouped(y):
            y[I] = x[I] + a * y[I]

    @ti.kernel
    def copy(self, a: ti.template(), b: ti.template()):
        for I in ti.grouped(a):
            b[I] = a[I]

    @ti.kernel
    def sub(self, a: ti.template(), b: ti.template(), out: ti.template()):
        for I in ti.grouped(a):
            out[I] = a[I] - b[I]

    @ti.kernel
    def _cg_Ap_dot(self, dt_s: ti.f32) -> ti.f64:
        """Ap = A p ; returns p.Ap"""
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.cg_p):
            rho = ti.max(self.rho[I], 0.0)
            v = (1.0 + dt_s * self.fleck[I] * c * rho * self.kP[I]) * self.cg_p[I]
            for k in ti.static(range(3)):
                for sgn in ti.static((-1, 1)):
                    J = I; J[k] = I[k] + sgn
                    if 0 <= J[k] < self.N:
                        v += dt_s * self.Dface(I, J) / self.dx_cm ** 2 * (self.cg_p[I] - self.cg_p[J])
                    else:
                        v += dt_s * self.bnd_coef(I) * self.cg_p[I]
            self.cg_Ap[I] = v
            s += ti.cast(self.cg_p[I], ti.f64) * ti.cast(v, ti.f64)
        return s

    @ti.kernel
    def _cg_update(self, alpha: ti.f64) -> ti.types.vector(2, ti.f64):
        """x += alpha p ; r -= alpha Ap ; z = r / diag ; returns (r.z, r.r)"""
        s = ti.Vector([0.0, 0.0], ti.f64)
        for I in ti.grouped(self.cg_x):
            self.cg_x[I] += alpha * self.cg_p[I]
            r = self.cg_r[I] - alpha * self.cg_Ap[I]
            self.cg_r[I] = r
            z = r / self.diag[I]
            self.cg_z[I] = z
            s += ti.Vector([ti.cast(r, ti.f64) * ti.cast(z, ti.f64), ti.cast(r, ti.f64) * ti.cast(r, ti.f64)])
        return s

    @ti.kernel
    def _cg_newdir(self, beta: ti.f64):
        for I in ti.grouped(self.cg_p):
            self.cg_p[I] = self.cg_z[I] + beta * self.cg_p[I]

    @ti.kernel
    def _load_mg(self, dt_s: ti.f32):
        """the FLD operator in the multigrid's (a, w) form on its finest grid"""
        for I in ti.grouped(self.E):
            rho = ti.max(self.rho[I], 0.0)
            a = 1.0 + dt_s * self.fleck[I] * c * rho * self.kP[I]
            for k in ti.static(range(3)):
                for sgn in ti.static((-1, 1)):
                    J = I; J[k] = I[k] + sgn
                    if not (0 <= J[k] < self.N):
                        a += dt_s * self.bnd_coef(I)
            n = self.N
            q = (I[0] * n + I[1]) * n + I[2]
            self.mg.a[q] = a
            for k in ti.static(range(3)):
                J = I; J[k] = I[k] + 1
                w = 0.0
                if J[k] < self.N:
                    w = dt_s * self.Dface(I, J) / self.dx_cm ** 2
                if ti.static(k == 0): self.mg.wx[q] = w
                if ti.static(k == 1): self.mg.wy[q] = w
                if ti.static(k == 2): self.mg.wz[q] = w

    @ti.kernel
    def _r_to_mg(self):
        for I in ti.grouped(self.cg_r):
            self.mg.b[(I[0] * self.N + I[1]) * self.N + I[2]] = self.cg_r[I]

    @ti.kernel
    def _mg_to_z(self) -> ti.f64:
        """z = multigrid result; returns r.z"""
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.cg_z):
            z = self.mg.x[(I[0] * self.N + I[1]) * self.N + I[2]]
            self.cg_z[I] = z
            s += ti.cast(self.cg_r[I], ti.f64) * ti.cast(z, ti.f64)
        return s

    def _precond_mg(self):
        self._r_to_mg()
        self.mg.vcycle()
        return self._mg_to_z()

    @ti.kernel
    def _cg_update_r(self, alpha: ti.f64) -> ti.f64:
        """x += alpha p ; r -= alpha Ap ; returns r.r"""
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.cg_x):
            self.cg_x[I] += alpha * self.cg_p[I]
            r = self.cg_r[I] - alpha * self.cg_Ap[I]
            self.cg_r[I] = r
            s += ti.cast(r, ti.f64) * ti.cast(r, ti.f64)
        return s

    # ---- device-side preconditioned CG: no CPU round trip inside an iteration;
    # ---- convergence is checked every CHECK iterations
    @ti.kernel
    def _d_Ap(self, dt_s: ti.f32):
        for I in ti.grouped(self.cg_p):
            rho = ti.max(self.rho[I], 0.0)
            v = (1.0 + dt_s * self.fleck[I] * c * rho * self.kP[I]) * self.cg_p[I]
            for k in ti.static(range(3)):
                for sgn in ti.static((-1, 1)):
                    J = I; J[k] = I[k] + sgn
                    if 0 <= J[k] < self.N:
                        v += dt_s * self.Dface(I, J) / self.dx_cm ** 2 * (self.cg_p[I] - self.cg_p[J])
                    else:
                        v += dt_s * self.bnd_coef(I) * self.cg_p[I]
            self.cg_Ap[I] = v
            ti.atomic_add(self.cgs[1], ti.cast(self.cg_p[I], ti.f64) * ti.cast(v, ti.f64))

    @ti.kernel
    def _d_update(self, jacobi: ti.i32):
        alpha = self.cgs[0] / ti.max(self.cgs[1], 1e-300)
        for I in ti.grouped(self.cg_x):
            self.cg_x[I] += alpha * self.cg_p[I]
            r = self.cg_r[I] - alpha * self.cg_Ap[I]
            self.cg_r[I] = r
            ti.atomic_add(self.cgs[2], ti.cast(r, ti.f64) * ti.cast(r, ti.f64))
            if jacobi == 1:
                z = r / self.diag[I]
                self.cg_z[I] = z
                ti.atomic_add(self.cgs[3], ti.cast(r, ti.f64) * ti.cast(z, ti.f64))

    @ti.kernel
    def _d_mg_z(self):
        for I in ti.grouped(self.cg_z):
            z = self.mg.x[(I[0] * self.N + I[1]) * self.N + I[2]]
            self.cg_z[I] = z
            ti.atomic_add(self.cgs[3], ti.cast(self.cg_r[I], ti.f64) * ti.cast(z, ti.f64))

    @ti.kernel
    def _d_newdir(self):
        beta = self.cgs[3] / ti.max(self.cgs[0], 1e-300)
        for I in ti.grouped(self.cg_p):
            self.cg_p[I] = self.cg_z[I] + beta * self.cg_p[I]

    @ti.kernel
    def _d_roll(self):
        self.cgs[4] = self.cgs[2]
        self.cgs[0] = self.cgs[3]
        self.cgs[1] = 0.0; self.cgs[2] = 0.0; self.cgs[3] = 0.0

    @ti.kernel
    def _d_init(self, rz: ti.f64):
        self.cgs[0] = rz
        self.cgs[1] = 0.0; self.cgs[2] = 0.0; self.cgs[3] = 0.0

    def ensure_cg(self):
        """make the default radiation solver's work arrays (diag, cg_r, cg_p, cg_Ap, cg_z) if they do
        not exist yet.  Called before every use (Hierarchy._composite_solve without
        --fast-radiation, fld_solve, radbench, tools); kernels that use them compile on first call,
        after this, so nothing compiled ever sees them change."""
        if not self._cg_ok:
            self.diag, self.cg_r, self.cg_p, self.cg_Ap, self.cg_z = [ti.field(RAD_FP, self._cg_shape)
                                                                      for _ in range(5)]
            self._cg_ok = True

    def fld_solve(self, dt_s, tol=1e-6, maxit=1000, check=8):
        """Solve A E = rhs by preconditioned conjugate gradients, run entirely on
        the GPU (Jacobi or multigrid preconditioner); the CPU only looks at the
        residual every `check` iterations.  Finer levels take their boundary
        values from the parent's solution."""
        self.ensure_cg()
        its = 0
        for k in range(self.newton + 1):
            its += self._fld_pass(dt_s, k, tol, maxit, check)
            if k < self.newton:
                self.newton_update(dt_s)
        self.copy(self.cg_x, self.E)
        self.fld_exchange(dt_s)
        return its

    def _fld_pass(self, dt_s, newton, tol, maxit, check):
        self.fld_setup(dt_s, newton); self.fld_diag(dt_s)
        p = self.parent
        if p is None:
            self.fld_rhs(dt_s, self.E, self.N, self.dx, ti.Vector(self.lo_np.astype(np.float32).tolist()))
        else:
            self.fld_rhs(dt_s, p.E, p.N, p.dx, ti.Vector(p.lo_np.astype(np.float32).tolist()))
        use_mg = self.mg is not None
        if use_mg:
            self._load_mg(dt_s); self.mg.build()
        if newton == 0:
            self.copy(self.E, self.cg_x)            # later passes start from the previous one
        self.fld_apply_A(self.cg_x, self.cg_Ap, dt_s)
        self.sub(self.rhs, self.cg_Ap, self.cg_r)
        b2 = self.dot(self.rhs, self.rhs) + 1e-300
        rr = self.dot(self.cg_r, self.cg_r)
        if use_mg:
            rz = self._precond_mg()
        else:
            self.precond(self.cg_r, self.cg_z)
            rz = self.dot(self.cg_r, self.cg_z)
        self.copy(self.cg_z, self.cg_p)
        self._d_init(rz)
        it = 0
        # Converged when every cell's residual is small against that cell's own value
        # (r_i / (A_ii max(E_i, E_floor)) < rtol).  A global criterion (|r| / |rhs|) is
        # dominated by dense, strongly absorbing cells, whose terms are ~1e9 larger, and
        # left errors in nearly empty cells far above their own energy (hot spots).
        # The residual is recomputed from scratch (b - A x) at every check and CG carries
        # on from it ("residual replacement"): in single precision, with row scales from 1
        # to ~1e9, the recursively updated residual drifts from the true one and CG can
        # report convergence while some cells are wildly wrong.
        rel = self.rel_resid(self.Efloor())
        while it < maxit and rel > self.rtol:
            for _ in range(check):
                self._d_Ap(dt_s)
                self._d_update(0 if use_mg else 1)
                if use_mg:
                    self._r_to_mg(); self.mg.vcycle(); self._d_mg_z()
                self._d_newdir()
                self._d_roll()
                it += 1
            self.fld_apply_A(self.cg_x, self.cg_Ap, dt_s)
            self.sub(self.rhs, self.cg_Ap, self.cg_r)
            if use_mg:
                rz = self._precond_mg()
            else:
                self.precond(self.cg_r, self.cg_z)
                rz = self.dot(self.cg_r, self.cg_z)
            self._d_init(rz)
            rel = self.rel_resid(self.Efloor())
        self.last_rel = rel
        return it

    rtol = 1e-3
    newton = 2                # re-linearisation passes after the first solve

    @ti.kernel
    def newton_update(self, dt_s: ti.f32):
        """gas temperature each cell reaches with this pass's exchange, kept between
        its old temperature and the radiation temperature (no overshoot)"""
        for I in ti.grouped(self.E):
            if self.kP[I] > 0 and self.m[I] > 0:
                rho = ti.max(self.rho[I], 1e-30)
                Cv = rho * (1.5 * self.gas.kmH * (self.mimu[I] / ti.max(self.m[I], 1e-30))) * KMS2
                q = self.emis[I] - dt_s * self.fleck[I] * c * rho * self.kP[I] * self.cg_x[I]   # gas -> radiation
                Tn = self.T[I] - q / Cv
                Tr = ti.pow(ti.max(self.cg_x[I], 0.0) / a_rad, 0.25)
                lo = ti.min(self.T[I], Tr); hi = ti.max(self.T[I], Tr)
                Tnew = ti.max(ti.min(ti.max(Tn, lo), hi), 2.7)
                ch = ti.abs(Tnew - self.Tstar[I]) / ti.max(self.Tstar[I], 2.7)
                ti.atomic_max(self.newton_change[None], ch)
                self.Tstar[I] = Tnew

    def Efloor(self):
        return float(max(self.E_bg, a_rad * 10.0 ** 4))      # errors below a 10 K field do not matter

    @ti.kernel
    def rel_resid(self, Ef: ti.f32) -> ti.f32:
        m = 0.0
        for I in ti.grouped(self.cg_r):
            d = self.diag[I] * ti.max(ti.abs(self.cg_x[I]), Ef)
            ti.atomic_max(m, ti.abs(self.cg_r[I]) / ti.max(d, 1e-37))
        return m

    # ------------------------- composite solve over all optically thick levels
    # Unknowns: the uncovered cells of every thick level.  Equations in volume form,
    # in units of the top thick level's cell: s^3 (1 + dt f c rho kP) E_i
    # + sum_j kap_ij (E_i - E_j) = s^3 (E0_i + emis_i), with s = dx / dx_top.
    # Within a level kap = kD D_face s; across a box edge a fine cell couples to the
    # coarse cell beside it with kap = kD D_face s_f^2 / ((s_f + s_c) / 2), the same
    # coefficient in both rows, so the system is symmetric and conserves energy.
    @ti.kernel
    def c_init(self):
        for I in ti.grouped(self.E):
            self.cg_x[I] = self.E[I] if self.covered[I] == 0 else 0.0

    @ti.kernel
    def c_rhs(self, s: ti.f32, top: ti.i32, kvac: ti.f32):
        for I in ti.grouped(self.E):
            r = 0.0
            if self.covered[I] == 0:
                r = s * s * s * (self.E0[I] + self.emis[I])
                if top == 1:
                    for k in ti.static(range(3)):
                        for sgn in ti.static((-1, 1)):
                            J = I; J[k] = I[k] + sgn
                            if not (0 <= J[k] < self.N):
                                r += kvac * s * s * self.E_bg
            self.rhs[I] = r

    @ti.kernel
    def c_matvec(self, x: ti.template(), out: ti.template(), dt_s: ti.f32, s: ti.f32, top: ti.i32,
                 kD: ti.f32, kvac: ti.f32, diag_only: ti.i32):
        for I in ti.grouped(x):
            if self.covered[I] == 0:
                rho = ti.max(self.rho[I], 0.0)
                a = s * s * s * (1.0 + dt_s * self.fleck[I] * c * rho * self.kP[I])
                v = a * x[I]
                for k in ti.static(range(3)):
                    for sgn in ti.static((-1, 1)):
                        J = I; J[k] = I[k] + sgn
                        if 0 <= J[k] < self.N:
                            if self.covered[J] == 0:
                                kap = kD * self.Dface(I, J) * s
                                a += kap
                                v += kap * (x[I] - x[J])
                        elif top == 1:
                            a += kvac * s * s
                            v += kvac * s * s * x[I]
                out[I] = a if diag_only == 1 else v
            else:
                out[I] = 1.0 if diag_only == 1 else x[I]

    @ti.kernel
    def c_interface(self, x: ti.template(), out: ti.template(), px: ti.template(), pout: ti.template(),
                    pDc: ti.template(), Np: ti.i32, dxp: ti.f32, lop: ti.types.vector(3, ti.f32),
                    s: ti.f32, sp: ti.f32, kD: ti.f32, diag_only: ti.i32):
        """flux between this level's edge cells and the parent cells beside them,
        added to both rows (diag_only: the diagonal terms only)"""
        for I in ti.grouped(x):
            if self.covered[I] == 0:
                for k in ti.static(range(3)):
                    for sgn in ti.static((-1, 1)):
                        J = I; J[k] = I[k] + sgn
                        if not (0 <= J[k] < self.N):
                            xg = self.lo_f[None] + (ti.cast(J, ti.f32) + 0.5) * self.dx
                            C = ti.cast(ti.floor((xg - lop) / dxp), ti.i32)
                            if 0 <= C[0] < Np and 0 <= C[1] < Np and 0 <= C[2] < Np:
                                D = 2.0 / (1.0 / ti.max(self.Dc[I], 1e-30) + 1.0 / ti.max(pDc[C], 1e-30))
                                kap = kD * D * s * s / (0.5 * (s + sp))
                                if diag_only == 1:
                                    out[I] += kap
                                    ti.atomic_add(pout[C], kap)
                                else:
                                    out[I] += kap * (x[I] - px[C])
                                    ti.atomic_add(pout[C], kap * (px[C] - x[I]))

    @ti.kernel
    def c_resid(self):
        for I in ti.grouped(self.rhs):
            self.cg_r[I] = self.rhs[I] - self.cg_Ap[I] if self.covered[I] == 0 else 0.0

    @ti.kernel
    def c_precond(self) -> ti.f64:
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.cg_r):
            z = self.cg_r[I] / self.diag[I]
            self.cg_z[I] = z
            s += ti.cast(self.cg_r[I], ti.f64) * ti.cast(z, ti.f64)
        return s

    @ti.kernel
    def c_update(self, alpha: ti.f64) -> ti.f64:
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.cg_x):
            self.cg_x[I] += alpha * self.cg_p[I]
            r = self.cg_r[I] - alpha * self.cg_Ap[I]
            self.cg_r[I] = r
            z = r / self.diag[I]
            self.cg_z[I] = z
            s += ti.cast(r, ti.f64) * ti.cast(z, ti.f64)
        return s

    @ti.kernel
    def c_newdir(self, beta: ti.f64):
        for I in ti.grouped(self.cg_p):
            self.cg_p[I] = self.cg_z[I] + beta * self.cg_p[I]

    # --- device-side CG arithmetic for the composite solve: dot products accumulate in a
    # shared scalar field S (f64: 0 rz, 1 pAp, 2 rz_new, 3 max relative residual,
    # 4 max relative change of T*), so the host reads one number every few iterations
    @ti.kernel
    def d_dot_pAp(self, S: ti.template()):
        for I in ti.grouped(self.cg_p):
            S[1] += ti.cast(self.cg_p[I], ti.f64) * ti.cast(self.cg_Ap[I], ti.f64)

    @ti.kernel
    def d_update(self, S: ti.template()):
        alpha = ti.cast(0.0, ti.f64)
        if S[1] > 0:
            alpha = S[0] / S[1]
        for I in ti.grouped(self.cg_x):
            self.cg_x[I] += alpha * self.cg_p[I]
            r = self.cg_r[I] - alpha * self.cg_Ap[I]
            self.cg_r[I] = r
            z = r / self.diag[I]
            self.cg_z[I] = z
            S[2] += ti.cast(r, ti.f64) * ti.cast(z, ti.f64)

    @ti.kernel
    def d_newdir(self, S: ti.template()):
        beta = ti.cast(0.0, ti.f64)
        if S[0] > 0:
            beta = S[2] / S[0]
        for I in ti.grouped(self.cg_p):
            self.cg_p[I] = self.cg_z[I] + beta * self.cg_p[I]

    @ti.kernel
    def d_precond(self, S: ti.template()):
        for I in ti.grouped(self.cg_r):
            z = self.cg_r[I] / self.diag[I]
            self.cg_z[I] = z
            S[0] += ti.cast(self.cg_r[I], ti.f64) * ti.cast(z, ti.f64)

    @ti.kernel
    def d_rel(self, S: ti.template(), Ef: ti.f32):
        for I in ti.grouped(self.cg_r):
            d = self.diag[I] * ti.max(ti.abs(self.cg_x[I]), Ef)
            ti.atomic_max(S[3], ti.cast(ti.abs(self.cg_r[I]) / ti.max(d, 1e-37), ti.f64))

    @ti.kernel
    def c_store(self):
        for I in ti.grouped(self.E):
            if self.covered[I] == 0:
                self.E[I] = self.cg_x[I]

    @ti.kernel
    def sum_E_unc(self) -> ti.f64:
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.E):
            if self.covered[I] == 0:
                s += ti.cast(self.E[I], ti.f64) * self.VF
        return s

    @ti.kernel
    def fld_exchange(self, dt_s: ti.f32):
        """Energy the gas gives the radiation, exactly as it entered the implicit
        solve (emission - absorption), applied only in leaf cells; escape is
        tallied at the root boundary."""
        for I in ti.grouped(self.E):
            if self.E[I] < 0:
                ti.atomic_add(self.tally[6], ti.cast(-self.E[I], ti.f64) * self.VF)   # clamp (numerical)
                self.E[I] = 0.0
            self.qc[I] = 0.0
            rho = ti.max(self.rho[I], 0.0)
            if self.covered[I] == 0 and self.kP[I] > 0:
                q = self.emis[I] - dt_s * self.fleck[I] * c * rho * self.kP[I] * self.E[I]
                Ts = ti.max(self.mT[I] / ti.max(self.m[I], 1e-30), 2.7)
                eth = rho * (1.5 * self.gas.kmH * (self.mimu[I] / ti.max(self.m[I], 1e-30))) * KMS2 * Ts
                if q < -3.0 * eth:                      # gas can absorb at most 3x its energy per step;
                    self.E[I] += -3.0 * eth - q         # the rest stays in this cell's radiation
                    q = -3.0 * eth
                # the gas's share is handed to the particles and applied in their
                # statistics cells (apply_rad / apply_dEq)
                self.qc[I] = -q * self.VF
                ti.atomic_add(self.tally[3], ti.cast(q, ti.f64) * self.VF)
            if self.bc_vac[None] == 1:                 # light leaving through an outflow boundary
                for k in ti.static(range(3)):
                    if I[k] == 0 or I[k] == self.N - 1:
                        ti.atomic_add(self.tally[2], ti.cast(dt_s, ti.f64) * 0.5 * c *
                                      ti.cast(self.E[I] - self.E_bg, ti.f64) * self.AF)

    @ti.kernel
    def apply_rad(self):
        """hand each particle in a leaf cell its mass share of the cell's radiative gain"""
        for p in range(self.gas.n[None]):
            if self.gas.lev_leaf[p] == self.level and self.gas.m[p] > 0:
                cc = self.cell_of(self.gas.x[p])
                if self.inside(cc):
                    self.gas.dEq[p] += self.qc[cc] * self.gas.m[p] / ti.max(self.m[cc], 1e-30)

    @ti.kernel
    def apply_dEq(self):
        """apply the particles' radiative gains in their statistics cells by scaling
        peculiar velocities and internal energies (energy conserving; what a cell
        cannot take is booked as a numerical correction)"""
        for I in ti.grouped(self.sq):
            self.sq[I] = 0.0
        for p in range(self.gas.n[None]):
            if self.gas.lev_stat[p] == self.level and self.gas.m[p] > 0:
                cc = self.cell_of(self.gas.x[p])
                if self.inside(cc):
                    self.sq[cc] += self.gas.dEq[p]
                else:
                    ti.atomic_add(self.tally[6], -ti.cast(self.gas.dEq[p], ti.f64))
                    self.gas.dEq[p] = 0.0
        for I in ti.grouped(self.sq):
            self.ss2[I] = 1.0
            if self.sq[I] != 0:
                eth = self.eth_cell(self.sm[I], self.smv[I], self.smv2[I], self.sme[I]) * self.VF
                s2 = 1.0
                if eth > 0:
                    s2 = ti.min(ti.max(1.0 + self.sq[I] / eth, 0.3), 4.0)
                ti.atomic_add(self.tally[6], ti.cast((s2 - 1.0) * eth - self.sq[I], ti.f64))
                self.ss2[I] = s2
        for p in range(self.gas.n[None]):
            if self.gas.lev_stat[p] == self.level and self.gas.m[p] > 0:
                cc = self.cell_of(self.gas.x[p])
                if self.inside(cc):
                    s2 = self.ss2[cc]
                    vb = self.svbar[cc]
                    self.gas.v[p] = vb + (self.gas.v[p] - vb) * ti.sqrt(s2)
                    self.gas.w[p] *= ti.sqrt(s2)
                    self.gas.e[p] *= s2
                    self.gas.dEq[p] = 0.0

    @ti.kernel
    def sum_E(self, only_covered: ti.i32) -> ti.f64:
        """radiation energy of the whole level (or of its covered cells) [1e40 erg]"""
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.E):
            if only_covered == 0 or self.covered[I] == 1:
                s += ti.cast(self.E[I], ti.f64) * self.VF
        return s

    @ti.kernel
    def mass_split(self) -> ti.types.vector(2, ti.f64):
        """gas mass in uncovered and in covered cells"""
        s = ti.Vector([0.0, 0.0], ti.f64)
        for I in ti.grouped(self.m):
            if self.covered[I] == 0:
                s[0] += ti.cast(self.m[I], ti.f64)
            else:
                s[1] += ti.cast(self.m[I], ti.f64)
        return s

    @ti.kernel
    def add_qc_by_mass(self, Q: ti.f64, Mtot: ti.f64):
        """give the gas in uncovered cells a share of gas->radiation exchange Q [1e40 erg]
        in proportion to its mass"""
        for I in ti.grouped(self.qc):
            if self.covered[I] == 0 and self.m[I] > 0:
                self.qc[I] += ti.cast(-Q * ti.cast(self.m[I], ti.f64) / Mtot, ti.f32)

    @ti.kernel
    def scale_qc(self, f: ti.f64):
        for I in ti.grouped(self.qc):
            self.qc[I] *= f

    @ti.kernel
    def scale_E(self, f: ti.f64):
        for I in ti.grouped(self.E):
            self.E[I] *= f

    @ti.kernel
    def restrict_to(self, Ep: ti.template(), o: ti.types.vector(3, ti.i32)):
        """average this level's E onto the parent cells it covers"""
        for I in ti.grouped(ti.ndrange(self.N // 2, self.N // 2, self.N // 2)):
            s = 0.0
            for d in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                s += self.E[2 * I + d]
            Ep[o + I] = s / 8.0

    @ti.kernel
    def init_from_parent(self, Ep: ti.template(), Tdp: ti.template(), Np: ti.i32, dxp: ti.f32,
                         lop: ti.types.vector(3, ti.f32)):
        for I in ti.grouped(self.E):
            x = self.lo_f[None] + (ti.cast(I, ti.f32) + 0.5) * self.dx
            self.E[I] = self.sample(Ep, Np, dxp, lop, x)
            self.Td[I] = self.sample(Tdp, Np, dxp, lop, x)

    @ti.kernel
    def mark_covered(self, o: ti.types.vector(3, ti.i32), n: ti.i32):
        for I in ti.grouped(self.covered):
            inside = 1
            for k in ti.static(range(3)):
                if I[k] < o[k] or I[k] >= o[k] + n:
                    inside = 0
            self.covered[I] = inside

    @ti.kernel
    def _rad_energy(self, thin: ti.i32) -> ti.f64:
        s = ti.cast(0.0, ti.f64)
        for I in ti.grouped(self.E):
            if self.covered[I] == 0:
                e = self.E[I]
                if thin == 1:
                    e = self.E_bg          # the free-streaming part is energy in transit, already tallied
                s += ti.cast(e, ti.f64) * self.VF
        return s

    def radiation_energy(self, thin=False):
        return self._rad_energy(1 if thin else 0) * 1e40

    # ------------------------------------------------------ gravity (isolated)
    def green(self):
        if self._green is None:
            N = self.N; n2 = 2 * N
            i = np.fft.fftfreq(n2, 1.0 / n2)
            X, Yy, Zz = np.meshgrid(i, i, i, indexing="ij")
            r = np.sqrt(X**2 + Yy**2 + Zz**2) * self.dx
            r[0, 0, 0] = 0.5 * self.dx            # softened self-cell
            self._green = fft_green(-CodeUnits.G / r * self.dx**3)
        return self._green

    def green_g(self):
        """Green function for fft_conv_g (period 2N+8; self cell softened as in green())"""
        if getattr(self, '_green_g', None) is None:
            P = 2 * self.N + 8
            i = np.fft.fftfreq(P, 1.0 / P)
            X, Yy, Zz = np.meshgrid(i, i, i, indexing="ij")
            r = np.sqrt(X**2 + Yy**2 + Zz**2) * self.dx
            r[0, 0, 0] = 0.5 * self.dx
            self._green_g = fft_green(-CodeUnits.G / r * self.dx**3)
        return self._green_g

    @ti.func
    def g_read(self, F: ti.template(), x):
        """--grav-levels sum: CIC read at x of the potential F (ghost-layer grid) and of its
        centred-difference acceleration [AU/yr^2]"""
        u = (x - self.lo_f[None]) / self.dx - 0.5
        b = ti.cast(ti.floor(u), ti.i32); fr = u - b
        a = ti.Vector([0.0, 0.0, 0.0]); ph = 0.0
        for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
            c = ti.max(ti.min(b + o + 2, self.N + 2), 1)
            wt = 1.0
            for k in ti.static(range(3)):
                wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
            ph += wt * F[c]
            for k in ti.static(range(3)):
                e = ti.Vector([0, 0, 0]); e[k] = 1
                a[k] += -wt * (F[c + e] - F[c - e]) / (2.0 * self.dx)
        return a, ph

    @ti.func
    def g_dread(self, F: ti.template(), x, mself):
        """--grav-levels sum-gradient: acceleration as the exact gradient of the CIC-read
        potential, -sum_o grad(w_o) F[o], plus (own level, mself = the particle's mass) the
        gradient of its own cloud's term, + mself grad(phi_self) / 2, so that the force is
        exactly minus the gradient of the booked Egrav"""
        u = (x - self.lo_f[None]) / self.dx - 0.5
        b = ti.cast(ti.floor(u), ti.i32); fr = u - b
        a = ti.Vector([0.0, 0.0, 0.0])
        f0 = F[ti.max(ti.min(b + 2, self.N + 2), 1)]       # subtracted: the weight gradients sum to 0
        for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
            c = ti.max(ti.min(b + o + 2, self.N + 2), 1)
            dw = ti.Vector([0.0, 0.0, 0.0])
            for k in ti.static(range(3)):
                d = (1.0 if o[k] == 1 else -1.0) / self.dx
                for j in ti.static(range(3)):
                    if ti.static(j != k):
                        d *= fr[j] if o[j] == 1 else 1.0 - fr[j]
                dw[k] = d
            ws = 0.0
            for o2 in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                w2 = 1.0
                for k in ti.static(range(3)):
                    w2 *= fr[k] if o2[k] == 1 else 1.0 - fr[k]
                ws += w2 * self.green_at(o - o2)
            a += dw * (-(F[c] - f0) + mself * ws)
        return a

    @ti.kernel
    def grav_gather(self, first: ti.i32):
        """--grav-levels sum: add this level's part of the acceleration to gas.ag: phs for
        particles whose leaf is finer, phb for this level's own (level 0 first zeroes it)"""
        for p in range(self.gas.n[None]):
            if first == 1:
                self.gas.ag[p] = ti.Vector([0.0, 0.0, 0.0])
            if self.gas.m[p] > 0:
                L = self.gas.lev_leaf[p]
                if ti.static(getattr(self.gas, 'grav_gread', False)):
                    if L > self.level:
                        self.gas.ag[p] += self.g_dread(self.phs, self.gas.x[p], 0.0)
                    elif L == self.level:
                        self.gas.ag[p] += self.g_dread(self.phb, self.gas.x[p], self.gas.m[p])
                else:
                    if L > self.level:
                        a, ph = self.g_read(self.phs, self.gas.x[p])
                        self.gas.ag[p] += a
                    elif L == self.level:
                        a, ph = self.g_read(self.phb, self.gas.x[p])
                        self.gas.ag[p] += a

    @ti.kernel
    def potential_energy_sum(self) -> ti.f64:
        """--grav-levels sum: this level's part of Egrav [M_sun (AU/yr)^2]: 1/2 m phs for
        finer particles, 1/2 m (phb - m phi_self) for this level's own"""
        s = ti.cast(0.0, ti.f64)
        for p in range(self.gas.n[None]):
            if self.gas.m[p] > 0:
                L = self.gas.lev_leaf[p]
                if L > self.level:
                    a, ph = self.g_read(self.phs, self.gas.x[p])
                    s += 0.5 * ti.cast(self.gas.m[p], ti.f64) * ti.cast(ph, ti.f64)
                elif L == self.level:
                    a, ph = self.g_read(self.phb, self.gas.x[p])
                    u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                    fr = u - ti.floor(u)
                    ps = 0.0
                    for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                        for o2 in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                            wt = 1.0
                            for k in ti.static(range(3)):
                                wt *= (fr[k] if o[k] == 1 else 1.0 - fr[k]) * (fr[k] if o2[k] == 1 else 1.0 - fr[k])
                            ps += wt * self.green_at(o - o2)
                    s += 0.5 * ti.cast(self.gas.m[p], ti.f64) * ti.cast(ph - ps * self.gas.m[p], ti.f64)
        return s

    def rho_set(self, kmin, kmax=1 << 20):
        """--grav-split particle: CIC density [code units, as rhoc] on this grid of the
        particles whose leaf level is in [kmin, kmax] (kmax open: the particles inside
        box kmin), with one ghost layer each side so no part of a cloud is cut off at a
        box face.  Returns an (N+2)^3 numpy array for fft_conv_x."""
        if getattr(self, "rhox", None) is None:
            self.rhox = ti.field(ti.f32, (self.N + 2,) * 3)
        self._rho_set(kmin, kmax)
        return self.rhox.to_numpy()

    @ti.kernel
    def _rho_set(self, kmin: ti.i32, kmax: ti.i32):
        for I in ti.grouped(self.rhox):
            self.rhox[I] = 0.0
        for p in range(self.gas.n[None]):
            w = self.gas.m[p]
            if w > 0 and kmin <= self.gas.lev_leaf[p] <= kmax:
                u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                b = ti.cast(ti.floor(u), ti.i32); fr = u - b
                for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                    c = b + o + 1
                    if 0 <= c[0] < self.N + 2 and 0 <= c[1] < self.N + 2 and 0 <= c[2] < self.N + 2:
                        wt = 1.0
                        for k in ti.static(range(3)):
                            wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
                        self.rhox[c] += w * wt / (self.dx ** 3)

    @ti.kernel
    def grad(self):
        """field = minus the difference of phi: centred 2nd order (default), or with
        --grav-stencil 4 the 4th-order antisymmetric stencil (2/3, -1/12) at cells 2..N-3
        (2nd order at 1 and N-2, one-sided at the faces 0 and N-1 as before).  CIC-read,
        a centred difference does work sin(u)/u = 1 - u^2/6 of the change of the CIC-read
        potential (u = k dx; the Etot drift), the 4th-order one 1 - O(u^4) (tools/t_stencil.py)"""
        for I in ti.grouped(self.phi):
            a = ti.Vector([0.0, 0.0, 0.0])
            for k in ti.static(range(3)):
                ip = I; im = I
                ip[k] = ti.min(I[k] + 1, self.N - 1); im[k] = ti.max(I[k] - 1, 0)
                a[k] = -(self.phi[ip] - self.phi[im]) / ((ip[k] - im[k]) * self.dx)
                if ti.static(getattr(self.gas, 'grav_stencil', 2) == 4):
                    if I[k] >= 2 and I[k] <= self.N - 3:
                        ip2 = I; im2 = I
                        ip2[k] = I[k] + 2; im2[k] = I[k] - 2
                        a[k] = -((2.0 / 3.0) * (self.phi[ip] - self.phi[im])
                                 - (1.0 / 12.0) * (self.phi[ip2] - self.phi[im2])) / self.dx
            self.acc[I] = a

    @ti.func
    def cic_vec(self, F: ti.template(), x):
        u = (x - self.lo_f[None]) / self.dx - 0.5
        b = ti.cast(ti.floor(u), ti.i32); fr = u - b
        a = ti.Vector([0.0, 0.0, 0.0])
        for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
            cc = ti.max(ti.min(b + o, self.N - 1), 0)
            wt = 1.0
            for k in ti.static(range(3)):
                wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
            a += wt * F[cc]
        return a

    # ------------------------------------------------------- kinetic pressure
    @ti.kernel
    def kp_deposit(self):
        """CIC sums of mass, momentum and second moments m(v v + w w) of all particles"""
        for I in ti.grouped(self.pmc):
            self.pmc[I] = 0.0; self.ppc[I] = ti.Vector([0., 0., 0.])
            self.pqc[I] = ti.Vector([0., 0., 0., 0., 0., 0.]); self.pcn[I] = 0.0
        for p in range(self.gas.n[None]):
            m = self.gas.m[p]
            if m > 0:
                v = self.gas.v[p]; w = self.gas.w[p]
                q = ti.Vector([v[0] * v[0] + w[0] * w[0], v[1] * v[1] + w[1] * w[1], v[2] * v[2] + w[2] * w[2],
                               v[0] * v[1] + w[0] * w[1], v[0] * v[2] + w[0] * w[2], v[1] * v[2] + w[1] * w[2]])
                u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                b = ti.cast(ti.floor(u), ti.i32); fr = u - b
                for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                    cc = b + o
                    if self.inside(cc):
                        wt = 1.0
                        for k in ti.static(range(3)):
                            wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
                        self.pmc[cc] += m * wt; self.ppc[cc] += m * wt * v; self.pqc[cc] += m * wt * q
                        self.pcn[cc] += wt

    @ti.func
    def _pi(self, I):
        """momentum-flux tensor per unit mass of a cell, Pi/rho... returned as the
        6-vector Pi*V (mass x (km/s)^2) together with the mean flow"""
        M = self.pmc[I]
        out = ti.Vector([0., 0., 0., 0., 0., 0.])
        ub = ti.Vector([0., 0., 0.])
        if M > 0:
            ub = self.ppc[I] / M
            q = self.pqc[I]
            out = q - M * ti.Vector([ub[0] * ub[0], ub[1] * ub[1], ub[2] * ub[2],
                                     ub[0] * ub[1], ub[0] * ub[2], ub[1] * ub[2]])
        return out, ub

    @ti.kernel
    def kp_fields(self):
        """-div(Pi)/rho and the flow's velocity gradient at interior cells (central
        differences); 0 elsewhere"""
        N = self.N
        for I in ti.grouped(self.pmc):
            self.akc[I] = ti.Vector([0., 0., 0.]); self.guc[I] = ti.Matrix.zero(ti.f32, 3, 3)
            self.ekc[I] = 0.0
            M = self.pmc[I]
            interior = I[0] >= 1 and I[0] <= N - 2 and I[1] >= 1 and I[1] <= N - 2 and I[2] >= 1 and I[2] <= N - 2
            if M > 0 and interior:
                f = ti.Vector([0., 0., 0.])
                Gm = ti.Matrix.zero(ti.f32, 3, 3)
                X = 0.0                           # div(Pi . u), central differences (telescoping)
                _, u0 = self._pi(I)
                for b in ti.static(range(3)):
                    e = ti.Vector([1 if k == b else 0 for k in ti.static(range(3))])
                    pp, up = self._pi(I + e); pm, um = self._pi(I - e)
                    # row b of the symmetric tensor, from the 6-vector (xx yy zz xy xz yz)
                    dpb = ti.Vector([0., 0., 0.])
                    if ti.static(b == 0):
                        dpb = ti.Vector([pp[0] - pm[0], pp[3] - pm[3], pp[4] - pm[4]])
                    elif ti.static(b == 1):
                        dpb = ti.Vector([pp[3] - pm[3], pp[1] - pm[1], pp[5] - pm[5]])
                    else:
                        dpb = ti.Vector([pp[4] - pm[4], pp[5] - pm[5], pp[2] - pm[2]])
                    f += dpb / (2.0 * self.dx)
                    Fp = 0.0; Fm = 0.0
                    if ti.static(b == 0):
                        Fp = pp[0] * up[0] + pp[3] * up[1] + pp[4] * up[2]
                        Fm = pm[0] * um[0] + pm[3] * um[1] + pm[4] * um[2]
                    elif ti.static(b == 1):
                        Fp = pp[3] * up[0] + pp[1] * up[1] + pp[5] * up[2]
                        Fm = pm[3] * um[0] + pm[1] * um[1] + pm[5] * um[2]
                    else:
                        Fp = pp[4] * up[0] + pp[5] * up[1] + pp[2] * up[2]
                        Fm = pm[4] * um[0] + pm[5] * um[1] + pm[2] * um[2]
                    X += (Fp - Fm) / (2.0 * self.dx)
                    Mp = self.pmc[I + e]; Mm = self.pmc[I - e]
                    du = ti.Vector([0., 0., 0.])
                    if Mp > 0 and Mm > 0:
                        du = (up - um) / (2.0 * self.dx)
                    elif Mp > 0:
                        du = (up - u0) / self.dx
                    elif Mm > 0:
                        du = (u0 - um) / self.dx
                    for a in ti.static(range(3)):
                        Gm[a, b] = du[a]
                self.akc[I] = -f / M            # (Pi V) / M: per unit mass, (km/s)^2 / AU
                self.guc[I] = Gm
                self.ekc[I] = -X / M

    @ti.kernel
    def kp_fields_s1(self, nmin: ti.f32):
        """Scheme 1: as kp_fields, but (a) a cell's force is trusted (kok=1) only if it and its 6
        neighbours hold >= nmin particles (CIC count) - sparse cells give a lone particle a
        self-force of order w^2/dx that pushes it from cell centres towards cell faces; (b) the
        differences are smoothed across the two transverse directions with weights (1,2,1)/4,
        which makes the stencil nearly isotropic (the plain 6-point stencil favours the axes)"""
        N = self.N
        for I in ti.grouped(self.pmc):
            self.akc[I] = ti.Vector([0., 0., 0.]); self.guc[I] = ti.Matrix.zero(ti.f32, 3, 3)
            self.ekc[I] = 0.0; self.kok[I] = ti.i8(0)
            M = self.pmc[I]
            interior = I[0] >= 2 and I[0] <= N - 3 and I[1] >= 2 and I[1] <= N - 3 and I[2] >= 2 and I[2] <= N - 3
            if M > 0 and interior:
                ok = self.pcn[I] >= nmin
                for b in ti.static(range(3)):
                    e = ti.Vector([1 if k == b else 0 for k in ti.static(range(3))])
                    if self.pcn[I + e] < nmin or self.pcn[I - e] < nmin:
                        ok = False
                f = ti.Vector([0., 0., 0.])
                Gm = ti.Matrix.zero(ti.f32, 3, 3)
                X = 0.0
                for b in ti.static(range(3)):
                    e = ti.Vector([1 if k == b else 0 for k in ti.static(range(3))])
                    t1 = ti.Vector([1 if k == (b + 1) % 3 else 0 for k in ti.static(range(3))])
                    t2 = ti.Vector([1 if k == (b + 2) % 3 else 0 for k in ti.static(range(3))])
                    dpb = ti.Vector([0., 0., 0.]); dF = 0.0
                    dub = ti.Vector([0., 0., 0.]); wu = 0.0
                    for j in ti.static(range(-1, 2)):
                        for k in ti.static(range(-1, 2)):
                            wt = (0.5 if j == 0 else 0.25) * (0.5 if k == 0 else 0.25)
                            J = I + j * t1 + k * t2
                            pp, up = self._pi(J + e); pm, um = self._pi(J - e)
                            if ti.static(b == 0):
                                dpb += wt * ti.Vector([pp[0] - pm[0], pp[3] - pm[3], pp[4] - pm[4]])
                                dF += wt * ((pp[0] * up[0] + pp[3] * up[1] + pp[4] * up[2]) - (pm[0] * um[0] + pm[3] * um[1] + pm[4] * um[2]))
                            elif ti.static(b == 1):
                                dpb += wt * ti.Vector([pp[3] - pm[3], pp[1] - pm[1], pp[5] - pm[5]])
                                dF += wt * ((pp[3] * up[0] + pp[1] * up[1] + pp[5] * up[2]) - (pm[3] * um[0] + pm[1] * um[1] + pm[5] * um[2]))
                            else:
                                dpb += wt * ti.Vector([pp[4] - pm[4], pp[5] - pm[5], pp[2] - pm[2]])
                                dF += wt * ((pp[4] * up[0] + pp[5] * up[1] + pp[2] * up[2]) - (pm[4] * um[0] + pm[5] * um[1] + pm[2] * um[2]))
                            if self.pmc[J + e] > 0 and self.pmc[J - e] > 0:
                                dub += wt * (up - um); wu += wt
                    f += dpb / (2.0 * self.dx)
                    X += dF / (2.0 * self.dx)
                    if wu > 0:
                        du = dub / (wu * 2.0 * self.dx)
                        for a in ti.static(range(3)):
                            Gm[a, b] = du[a]
                # the smoothed sums divide by the smoothed mass, so a lone heavy neighbour does not
                # dominate a light cell
                Ms = 0.0
                for j in ti.static(range(-1, 2)):
                    for k in ti.static(range(-1, 2)):
                        for l in ti.static(range(-1, 2)):
                            Ms += (0.5 if j == 0 else 0.25) * (0.5 if k == 0 else 0.25) * (0.5 if l == 0 else 0.25) * self.pmc[I + ti.Vector([j, k, l])]
                self.akc[I] = -f / Ms
                self.guc[I] = Gm
                self.ekc[I] = -X / Ms
                if ok:
                    self.kok[I] = ti.i8(1)

    @ti.kernel
    def kp_to_particles_s1(self):
        """Scheme 1: the finest level that contains the particle and whose 8 interpolation cells
        are all trusted wins (called coarse -> fine).  Particles with no such level get no
        pressure force (their old one is cleared first, see Gas.kp_clear)"""
        N = self.N
        for p in range(self.gas.n[None]):
            if self.gas.m[p] > 0 and self.gas.lev_leaf[p] >= self.level:
                u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                b = ti.cast(ti.floor(u), ti.i32); fr = u - b
                if b.min() >= 2 and b.max() + 1 <= N - 3:
                    good = True
                    for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                        if self.kok[b + o] == 0:
                            good = False
                    if good:
                        self.gas.kp_ok[p] = ti.i8(1)
                    if good and self.gas.kp[p] > 0.5:
                        a = ti.Vector([0., 0., 0.]); Gm = ti.Matrix.zero(ti.f32, 3, 3); ek = 0.0
                        for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                            wt = 1.0
                            for k in ti.static(range(3)):
                                wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
                            a += wt * self.akc[b + o]; Gm += wt * self.guc[b + o]; ek += wt * self.ekc[b + o]
                        self.gas.akp[p] = a; self.gas.gkp[p] = Gm; self.gas.ekp[p] = ek

    @ti.kernel
    def kp_to_particles(self):
        """hand -div(Pi)/rho and the velocity gradient to the kinetic-pressure particles
        whose statistics level is this one or finer, where this level's interpolation
        stencil is interior (called coarse -> fine: the finest such level wins)"""
        N = self.N
        for p in range(self.gas.n[None]):
            lv = self.gas.lev_leaf[p] if self.gas.kp_lev[None] == 1 else self.gas.lev_stat[p]
            if self.gas.kp[p] > 0.5 and self.gas.m[p] > 0 and lv >= self.level:
                u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                b = ti.cast(ti.floor(u), ti.i32); fr = u - b
                if b.min() >= 1 and b.max() + 1 <= N - 2:
                    a = ti.Vector([0., 0., 0.]); Gm = ti.Matrix.zero(ti.f32, 3, 3); ek = 0.0
                    for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                        wt = 1.0
                        for k in ti.static(range(3)):
                            wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
                        a += wt * self.akc[b + o]; Gm += wt * self.guc[b + o]; ek += wt * self.ekc[b + o]
                    self.gas.akp[p] = a; self.gas.gkp[p] = Gm; self.gas.ekp[p] = ek

    @ti.func
    def grav_acc(self, p):
        """gravitational acceleration of particle p [AU/yr^2]: default, this level's centred-
        difference field, CIC-read; --grav-levels sum: gas.ag, filled by Hierarchy.grav_gather"""
        a = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(getattr(self.gas, 'grav_sum', False)):
            a = self.gas.ag[p]
        else:
            a = self.cic_vec(self.acc, self.gas.x[p])
        return a

    @ti.kernel
    def kick(self, dt_yr: ti.f32):
        """v += a dt for particles whose leaf is this level (AU/yr^2 -> km/s)"""
        for p in range(self.gas.n[None]):
            if self.gas.lev_leaf[p] == self.level and self.gas.m[p] > 0:
                self.gas.v[p] += self.grav_acc(p) * dt_yr / AU_YR_PER_KMS

    @ti.kernel
    def kick_rung(self, tau: ti.i32, unit: ti.f32):
        """half kick, 0.5 unit 2^rung [yr], for this level's particles whose step
        starts or ends at integer time tau (2^rung divides tau)"""
        self._k_kick(tau, unit)

    @ti.kernel
    def kick_rung_t(self, tau: ti.i32, unit: ti.f32):
        """kick_rung with --kick-sums tree: the same kicks, energy ledger summed without
        float64 atomic adds"""
        self._k_kick_t(tau, unit)

    @ti.func
    def _k_kick(self, tau, unit):
        # original ledger sums: float64 atomic adds per particle (default)
        for p in range(self.gas.n[None]):
            c = self._kick_one(p, tau, unit)
            if c[0] != 0:
                ti.atomic_add(self.gas.kp_R[None], c[0])
            if c[1] != 0:
                ti.atomic_add(self.gas.kp_Rp[0], c[1])
            if c[2] != 0:
                ti.atomic_add(self.gas.kp_Rp[1], c[2])
            if c[3] != 0:
                ti.atomic_add(self.gas.kp_Rp[3], c[3])
            if c[4] != 0:
                ti.atomic_add(self.gas.kp_Rp[4], c[4])

    @ti.func
    def _k_kick_t(self, tau, unit):
        # --kick-sums tree (opt-in, 6 Dec; PRINCIPLES rule 8): KS_TT threads each kick every
        # KS_TT-th particle and keep private float64 totals of the five ledger entries; one
        # block of KS_TU threads then adds them in shared memory, and its thread 0 adds the
        # results to the ledger with a plain read-modify-write (one writer, so no atomic).
        # Same per-particle arithmetic as _k_kick; only the order of the float64 sums differs
        # (round-off).  On an RTX 5090 the atomic version cost ~3.9 ms per launch.
        n = self.gas.n[None]
        nk = (n + KS_TT - 1) // KS_TT
        for t in range(KS_TT):
            a = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0], dt=ti.f64)
            for kk in range(nk):
                p = t + kk * KS_TT
                if p < n:
                    a += self._kick_one(p, tau, unit)
            for j in ti.static(range(5)):
                self.gas.kpart[j * KS_TT + t] = a[j]
        ti.loop_config(block_dim=KS_TU)
        for u in range(KS_TU):
            sh = ti.simt.block.SharedArray((5 * KS_TU,), ti.f64)
            for j in ti.static(range(5)):
                b = ti.cast(0.0, ti.f64)
                for k in range(KS_TT // KS_TU):
                    b += self.gas.kpart[j * KS_TT + u + k * KS_TU]
                sh[j * KS_TU + u] = b
            ti.simt.block.sync()
            st = KS_TU // 2
            while st > 0:
                if u < st:
                    for j in ti.static(range(5)):
                        # not +=: Taichi compiles += on shared memory as an atomic add
                        sh[j * KS_TU + u] = sh[j * KS_TU + u] + sh[j * KS_TU + u + st]
                ti.simt.block.sync()
                st //= 2
            if u == 0:
                self.gas.kp_R[None] = self.gas.kp_R[None] + sh[0]
                self.gas.kp_Rp[0] = self.gas.kp_Rp[0] + sh[KS_TU]
                self.gas.kp_Rp[1] = self.gas.kp_Rp[1] + sh[2 * KS_TU]
                self.gas.kp_Rp[3] = self.gas.kp_Rp[3] + sh[3 * KS_TU]
                self.gas.kp_Rp[4] = self.gas.kp_Rp[4] + sh[4 * KS_TU]

    @ti.func
    def _kick_one(self, p, tau, unit):
        """the half kick of particle p, if its leaf is this level and its step starts or ends
        at tau; returns its float64 ledger contributions (kp_R, kp_Rp[0], kp_Rp[1],
        kp_Rp[3], kp_Rp[4])"""
        c = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0], dt=ti.f64)
        if self.gas.lev_leaf[p] == self.level and self.gas.m[p] > 0:
            r = self.gas.rung[p]
            if tau % (1 << r) == 0:
                h = 0.5 * unit * ti.cast(1 << r, ti.f32)
                vg0 = self.gas.v[p]
                dvg = self.grav_acc(p) * h / AU_YR_PER_KMS
                self.gas.v[p] += dvg
                if self.gas.kp[p] > 0.5 and self.gas.kp_req[None] == 2:
                    # SPH pressure: pair force on the bulk motion, P dV + viscous heating of the
                    # random motion (energy exact in the pair sums); only a floor is booked
                    v0 = self.gas.v[p]; w0 = self.gas.w[p]
                    ah = self.gas.akp[p] * (h * AU_YR_PER_KMS)
                    self.gas.v[p] = v0 + ah
                    th0 = 0.5 * w0.dot(w0)
                    # the heating rate ekp is minus the pair work at the force-time velocity vf;
                    # the work actually done in this kick is ah.vbar, vbar the mean velocity over
                    # the whole kick (gravity + pressure).  The difference comes out of the
                    # random motion; then energy is exact for the pair sums at any step size.
                    # (vbar must include the gravity kick: with vbar - vf = ah/2 only, a core in
                    # equilibrium, where gravity and pressure kicks cancel, was heated by
                    # |g|^2 h^2 every kick)
                    vf = self.gas.vkp[p]
                    vbar = 0.5 * (vg0 + v0 + ah)
                    if ti.static(KP_OLD_DKX):
                        vbar = v0 + 0.5 * ah
                    dKx = (vbar - vf).dot(ah)
                    th1 = th0 + self.gas.ekp[p] * (h * AU_YR_PER_KMS) - dKx
                    c[3] += ti.cast(self.gas.m[p] * (th1 - th0), ti.f64)
                    thc = ti.max(th1, 0.25 * th0)
                    c[0] += -ti.cast(self.gas.m[p] * (thc - th1), ti.f64)
                    c[1] += -ti.cast(self.gas.m[p] * (thc - th1), ti.f64)
                    if th0 > 0:
                        self.gas.w[p] = w0 * self.gas.sqrt_ratio(thc, th0)
                    elif thc > 0:
                        self.gas.w[p] = ti.sqrt(2.0 * thc) * self.gas.iso()
                elif self.gas.kp_req[None] == 2 and self.gas.kp[p] < 0.5:
                    # SPH: a free-streaming particle next to kinetic-pressure ones takes its
                    # share of their pair forces.  Its own P dV term and the part of the work
                    # done on its thermal (not mean) velocity go to the energy correction kp_R
                    # The energy it should gain beyond the kick's own work (its P dV term,
                    # minus the work on its thermal velocity) changes its own thermal
                    # (peculiar) speed about the cell's mean flow; only what the floor holds
                    # back goes to kp_R
                    ah = self.gas.akp[p] * (h * AU_YR_PER_KMS)
                    if ah.dot(ah) > 0 or self.gas.ekp[p] != 0:
                        v0 = self.gas.v[p]
                        vr_ = v0 + ah
                        vbar = 0.5 * (vg0 + vr_)
                        dEth = self.gas.ekp[p] * (h * AU_YR_PER_KMS) - (vbar - self.gas.vkp[p]).dot(ah)
                        ub = self.gas.ubar[p] + ah
                        dv = vr_ - ub
                        th0 = 0.5 * dv.dot(dv)
                        thc = ti.max(th0 + dEth, 0.25 * th0)
                        v1 = vr_
                        if th0 > 1e-12:
                            v1 = ub + dv * self.gas.sqrt_ratio(thc, th0)
                        self.gas.v[p] = v1
                        rb = self.gas.m[p] * (dEth - 0.5 * (v1.dot(v1) - vr_.dot(vr_)))
                        c[0] += ti.cast(rb, ti.f64)
                        c[2] += ti.cast(rb, ti.f64)
                elif self.gas.kp[p] > 0.5:
                    # pressure force on the bulk motion.  The particle's total energy
                    # changes by the mesh's energy flux, -div(Pi.u)/rho (conservative:
                    # it only moves energy between cells); what the force did not put
                    # into the bulk motion goes into (or comes out of) the random motion
                    # (the P dV heating).  Only the floor on the random motion is booked.
                    v0 = self.gas.v[p]; w0 = self.gas.w[p]
                    ah = self.gas.akp[p] * (h * AU_YR_PER_KMS)
                    v1 = v0 + ah
                    dK = 0.5 * (v1.dot(v1) - v0.dot(v0))
                    # the work on the local mean flow: the particle's own deviation from
                    # it does work of random sign, booked (sums to ~0) instead of heating
                    ub = self.gas.ubar[p]
                    dKm = ub.dot(ah) + 0.5 * ah.dot(ah)
                    dEs = self.gas.ekp[p] * (h * AU_YR_PER_KMS)
                    c[3] += ti.cast(self.gas.m[p] * dEs, ti.f64)
                    th0 = 0.5 * w0.dot(w0)
                    th1 = th0 + dEs - dKm
                    thc = ti.max(th1, 0.25 * th0)
                    rb = -self.gas.m[p] * ((thc - th1) + (dK - dKm))
                    c[0] += ti.cast(rb, ti.f64)
                    c[1] += ti.cast(rb, ti.f64)
                    w1 = w0
                    if th0 > 0:
                        w1 = w0 * self.gas.sqrt_ratio(thc, th0)
                    elif thc > 0:
                        w1 = ti.sqrt(2.0 * thc) * self.gas.iso()
                    self.gas.v[p] = v1; self.gas.w[p] = w1
                # diagnostic: work of the gravity kick at the mean velocity over the whole
                # kick (gravity + pressure), so that gravity and pressure work add up to
                # the kick's kinetic-energy change (with the gravity-only velocities a core
                # near equilibrium books +-m (g h)^2 / 2 per kick on each side)
                c[4] += ti.cast(0.5 * self.gas.m[p] * (vg0 + self.gas.v[p]).dot(dvg), ti.f64)
        return c

    @ti.func
    def green_at(self, d):
        r = ti.sqrt(ti.cast(d.dot(d), ti.f32)) * self.dx
        if d.dot(d) == 0:
            r = 0.5 * self.dx
        return -CodeUnits.G / r

    @ti.kernel
    def potential_energy(self) -> ti.f64:
        """sum of m (phi - phi_self)/2 over particles whose leaf is this level
        [M_sun (AU/yr)^2].  phi_self, the potential of a particle's own CIC cloud,
        exerts no force but would add noise as particles move between cells."""
        s = ti.cast(0.0, ti.f64)
        for p in range(self.gas.n[None]):
            if self.gas.lev_leaf[p] == self.level and self.gas.m[p] > 0:
                u = (self.gas.x[p] - self.lo_f[None]) / self.dx - 0.5
                b = ti.cast(ti.floor(u), ti.i32); fr = u - b
                ph = 0.0; ps = 0.0
                for o in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                    cc = ti.max(ti.min(b + o, self.N - 1), 0)
                    wt = 1.0
                    for k in ti.static(range(3)):
                        wt *= fr[k] if o[k] == 1 else 1.0 - fr[k]
                    ph += wt * self.phi[cc]
                    for o2 in ti.static(ti.grouped(ti.ndrange(2, 2, 2))):
                        wt2 = 1.0
                        for k in ti.static(range(3)):
                            wt2 *= fr[k] if o2[k] == 1 else 1.0 - fr[k]
                        ps += wt * wt2 * self.green_at(o - o2)
                s += 0.5 * ti.cast(self.gas.m[p], ti.f64) * ti.cast(ph - ps * self.gas.m[p], ti.f64)
        return s

    @ti.kernel
    def drift(self, dt_yr: ti.f32) -> ti.i32:
        """x += v dt; particles leaving the root box are removed (flag m = 0) and
        the energy they carry is tallied."""
        lost = 0
        for p in range(self.gas.n[None]):
            if self.gas.m[p] > 0:
                self.gas.x[p] += self.gas.v[p] * AU_YR_PER_KMS * dt_yr
                cc = self.cell_of(self.gas.x[p])
                if not self.inside(cc):
                    cc2 = ti.max(ti.min(cc, self.N - 1), 0)
                    f2 = self.gas.f2[p]; fi = self.gas.fi[p]
                    es = 0.5 * self.gas.v[p].dot(self.gas.v[p]) + 0.5 * self.gas.w[p].dot(self.gas.w[p]) + self.gas.e[p] + \
                        self.gas.eD * (1 - f2 - fi) + (self.gas.eD + self.gas.eI) * fi        # (km/s)^2
                    ep = self.phi[cc2] * (AU / yr / KMS) ** 2
                    ti.atomic_add(self.tally[5], ti.cast(self.gas.m[p], ti.f64) * ti.cast(es + ep, ti.f64) *
                                  (M_sun * KMS2 / 1e40))
                    self.gas.m[p] = 0.0; self.gas.v[p] = ti.Vector([0., 0., 0.]); lost += 1
                    self.gas.w[p] = ti.Vector([0., 0., 0.]); self.gas.kp[p] = 0.0
        return lost

    def drift_c(self, dt_yr):
        """drift() with compensated rounding (--compensated-drift on, opt-in, 7 Dec).  Positions
        are float32 in AU; near the core (~20 AU from the origin) their spacing is ~2e-6 AU, and a
        short substep's move v dt is often below half of it, so x += v dt rounded to no move at all
        (be_500k_5090: 30-65% of the position components each substep in the first-core phase).
        Here the new position is formed in float64 as x + (v dt + xr), rounded to float32, and the
        part rounding dropped is kept in xr for the next drift (float64 arithmetic rather than
        Kahan's float32 trick, which fast-math may reorder away).  Particles leaving the root box:
        removed and their energy booked in tally[5] as in drift(), but without a float64 atomic
        (PRINCIPLES rule 8): each one's energy goes into Gas.eesc and the few non-zero entries are
        summed on the host in the substeps where any particle left."""
        g = self.gas
        if g.eesc is None:
            g.eesc = ti.field(ti.f64, g.n_max)          # created once, before _drift_c compiles
        lost = self._drift_c(dt_yr)
        if lost:
            e = g.eesc.to_numpy()[:g.n[None]]
            self.tally[5] += float(e.sum())
            g.eesc.fill(0.0)
        return lost

    @ti.kernel
    def _drift_c(self, dt_yr: ti.f32) -> ti.i32:
        lost = 0
        for p in range(self.gas.n[None]):
            if self.gas.m[p] > 0:
                x64 = ti.cast(self.gas.x[p], ti.f64) + (ti.cast(self.gas.v[p], ti.f64) * ti.cast(AU_YR_PER_KMS * dt_yr, ti.f64)
                                                        + ti.cast(self.gas.xr[p], ti.f64))
                xn = ti.cast(x64, ti.f32)
                self.gas.xr[p] = ti.cast(x64 - ti.cast(xn, ti.f64), ti.f32)
                self.gas.x[p] = xn
                cc = self.cell_of(self.gas.x[p])
                if not self.inside(cc):
                    cc2 = ti.max(ti.min(cc, self.N - 1), 0)
                    f2 = self.gas.f2[p]; fi = self.gas.fi[p]
                    es = 0.5 * self.gas.v[p].dot(self.gas.v[p]) + 0.5 * self.gas.w[p].dot(self.gas.w[p]) + self.gas.e[p] +                         self.gas.eD * (1 - f2 - fi) + (self.gas.eD + self.gas.eI) * fi        # (km/s)^2
                    ep = self.phi[cc2] * (AU / yr / KMS) ** 2
                    self.gas.eesc[p] = ti.cast(self.gas.m[p], ti.f64) * ti.cast(es + ep, ti.f64) * (M_sun * KMS2 / 1e40)
                    self.gas.m[p] = 0.0; self.gas.v[p] = ti.Vector([0., 0., 0.]); lost += 1
                    self.gas.w[p] = ti.Vector([0., 0., 0.]); self.gas.kp[p] = 0.0
                    self.gas.xr[p] = ti.Vector([0., 0., 0.])
        return lost
