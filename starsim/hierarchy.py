"""Nested refinement levels.

Level 0 is the root box.  When the Jeans length at the density peak of the
finest level falls below `refine_jeans` cells, a new level is added: a box half
the size with the same number of cells (so cells half the size), centred on the
peak and aligned with the parent's cells.  Up to `max_levels` levels.

Gravity: each level's potential is the parent's potential of the mass OUTSIDE
the child box (interpolated) plus the child's own isolated potential of the
mass inside it, so the inside mass is counted once, at the finer resolution.
Default: "inside" is by cell (the child's CIC deposit cut at its faces, the parent's
deposit in the cells under the box) - a particle within a cell of a face is then
counted with weight 0.75-1.25 by the child (tools/t_gravb.py).  --grav-split particle
(grav_split = True): "inside" is the particles whose leaf is the child or finer, on
both grids, clouds kept whole (one ghost layer) - every particle counted exactly once;
a level's own particles are deposited as shell (leaf = level) + inner (leaf > level),
so the child gets outside + shell without any subtraction.

--grav-levels sum (grav_sum = True, experimental, 3 Dec): no potential is handed from
parent to child.  Each level k solves phs_k (particles of leaf exactly k) and phb_k (all
particles in box k), both on cells -2..N+1.  A particle of leaf L feels the sum over k < L
of phs_k plus phb_L, each CIC-read on its own grid: every pair of particles interacts
through one grid, with the same stencil both ways (forces reciprocal, one pair energy).
The nested scheme above is not reciprocal across a level boundary (tools/t_gpair.py:
1-20% force asymmetry), which is the Etot drift of the first-core runs.

Radiation: levels are solved coarse to fine; a child takes its boundary values
from its parent and its solution is averaged back onto the parent.
"""
import os
import numpy as np
import taichi as ti
from .grid import Mesh, fft_conv, fft_conv_x, fft_conv_g, _cp, KMS2
from .constants import c, AU, yr, M_sun, G, k_B, m_H

try:
    from scipy.ndimage import map_coordinates as _mapc
except Exception:
    _mapc = None


def _interp_child(phi_p, o, N):
    """trilinear interpolation of a parent field onto child cell centres"""
    j = (np.arange(N) + 0.5) / 2.0 - 0.5
    if _mapc is not None:
        g = np.meshgrid(o[0] + j, o[1] + j, o[2] + j, indexing="ij")
        return _mapc(phi_p, g, order=1, mode="nearest").astype(np.float32)
    # separable fallback
    out = phi_p
    for ax in range(3):
        x = np.clip(o[ax] + j, 0, phi_p.shape[ax] - 1)
        i0 = np.floor(x).astype(int); i1 = np.minimum(i0 + 1, phi_p.shape[ax] - 1); f = x - i0
        a = np.take(out, i0, axis=ax); b = np.take(out, i1, axis=ax)
        sh = [1, 1, 1]; sh[ax] = -1
        out = a * (1 - f.reshape(sh)) + b * f.reshape(sh)
    return out.astype(np.float32)


@ti.data_oriented
class _LevelKernels:
    """--lev-loops (opt-in, 5 Dec): Hierarchy.deposit as one kernel holding every level's
    loops of Mesh.deposit, assign_levels, deposit_stats and cell_stats (the same ti.funcs, in
    the same order): one call instead of four per level, the same GPU work.  Compiled for one
    set of levels; Hierarchy makes a new one when the levels change."""
    def __init__(self, levels):
        self.levels, self.nl = list(levels), len(levels)

    @ti.kernel
    def deposit_all(self, smask: ti.i32):
        for k in ti.static(range(self.nl)):
            self.levels[k]._k_deposit()
        for k in ti.static(range(self.nl)):              # coarse -> fine: the finest level wins
            self.levels[k]._k_assign()
        for k in ti.static(range(self.nl)):
            self.levels[k]._k_dstats((smask >> k) & 1)
        for k in ti.static(range(self.nl)):
            self.levels[k]._k_cstats()

    @ti.kernel
    def kick_all(self, tau: ti.i32, unit: ti.f32):
        for k in ti.static(range(self.nl)):
            self.levels[k]._k_kick(tau, unit)

    @ti.kernel
    def kick_all_t(self, tau: ti.i32, unit: ti.f32):
        for k in ti.static(range(self.nl)):
            self.levels[k]._k_kick_t(tau, unit)

    @ti.kernel
    def locals_all(self, R: ti.types.matrix(3, 3, ti.f32), off: ti.types.vector(3, ti.f32), M: ti.i32,
                   lmask: ti.i32):
        for k in ti.static(range(self.nl)):
            self.levels[k]._k_locals(R, off, M, (lmask >> k) & 1)


@ti.kernel
def _f2nd(f: ti.template(), a: ti.types.ndarray(dtype=ti.f32, ndim=3)):
    for I in ti.grouped(f):
        a[I] = f[I]


@ti.kernel
def _nd2f(a: ti.types.ndarray(dtype=ti.f32, ndim=3), f: ti.template()):
    for I in ti.grouped(f):
        f[I] = a[I]


class _DevGrid:
    """--gpu-gravity: an N^3 f32 buffer that Taichi kernels and CuPy both use (no copy
    through the host; same CUDA context and default stream, so launches stay in order)"""
    def __init__(self, N):
        from taichi.lang import impl
        self.nd = ti.ndarray(ti.f32, (N, N, N))
        ptr = impl.get_runtime().prog.get_ndarray_data_ptr_as_int(self.nd.arr)
        mem = _cp.cuda.UnownedMemory(ptr, N ** 3 * 4, self.nd)
        self.cp = _cp.ndarray((N, N, N), _cp.float32, _cp.cuda.MemoryPointer(mem, 0))


@ti.kernel
def _s_roll(S: ti.template()):
    S[0] = S[2]; S[1] = 0.0; S[2] = 0.0


@ti.kernel
def _s_clear(S: ti.template()):
    for k in range(8):
        S[k] = 0.0


class Hierarchy:
    def __init__(self, gas, N, L, max_levels=12, refine_jeans=8.0, n_min=8, **mesh_kw):
        self.gas, self.N, self.max_levels, self.refine_jeans = gas, N, max_levels, refine_jeans
        self.mesh_kw = dict(mesh_kw, n_min=n_min)
        self.M = int(np.ceil(np.sqrt(3.0) * N)) + 2        # rotated collision lattice spans the box diagonal
        gas.alloc_cells(max_levels * self.M ** 3)
        self._rng = np.random.default_rng(12345)
        self.k_thick = 0          # levels below this index are optically thin (free streaming)
        self.L_out = 0.0          # luminosity leaving the optically thick region [1e40 erg/s]
        self.tau_thin = 0.1
        # True (default): the code paths that ran be_500k_v2 for hours.  False enables the
        # experimental speed-ups of 27 Nov (device-side CG scalars, statistics only for
        # levels whose step ends, Newton early exit), which produced NaNs on the GPU
        self.safe_mode = True
        self.fast_radiation = False
        # packed solver options (opt-in, 5 Dec; only with fast_radiation): CG with two
        # kernels per iteration; multigrid preconditioner (sweeps, coarsest sweeps, damping)
        self.rad_fused = False
        self.rad_precond = "jacobi"
        self.rad_mg = (1, 8, 0.8)
        self.rad_sums = "atomic"         # --rad-sums tree (opt-in, 6 Dec): CG sums without f64 atomics
        self.rad_cg64 = False            # --rad-cg64 on (opt-in, 8 Dec): packed CG vectors in float64
        self.rad_atol = None             # --rad-atol X (opt-in, 8 Dec): packed CG absolute tolerance near the floor, units of E_floor
        self.rad_extrap = 0.0            # --rad-extrap on (opt-in, 8 Dec): CG start extrapolated from the last two solves
        self.rad_lean = False            # --rad-lean on (opt-in, 8 Dec): fewer memory passes per CG iteration
        self.kick_sums = "atomic"        # --kick-sums tree (opt-in, 6 Dec): kick energy ledger without f64 atomics
        self.compensated_drift = False   # --compensated-drift on (opt-in, 7 Dec): drift keeps what float32 rounding drops
        # launch/wait reductions (opt-in, 5 Dec): --lev-loops one deposit kernel for all levels;
        # --gpu-gravity FFTs and interpolation on the GPU without host copies (needs CuPy);
        # --few-reads one host read per CG check in the packed radiation solver
        self.lev_loops = False
        self.gpu_gravity = False
        self.few_reads = False
        self.robust_dt = False
        # kinetic-pressure mode for dense gas (off unless set by the run)
        self.kp_on = False
        self.kp_rho_on, self.kp_rho_off, self.kp_relax = 1e-13, 3e-14, 3.0
        self.kp_scheme, self.kp_nmin = 0, 8.0     # 1: trusted-cell / isotropic mesh pressure (--kp-mesh 1)        # True: Courant step from the gas (cell bulk speed + sound speed)   # True: the packed all-levels solver (radpack.py, --fast-radiation)
        self.grav_split = False   # --grav-split particle: inside mass of a box split by particle
        self.grav_sum = bool(getattr(gas, 'grav_sum', False))   # --grav-levels sum (set on gas before this)
        if self.grav_sum and getattr(gas, 'ag', None) is None:
            gas.ag = ti.Vector.field(3, ti.f32, gas.n_max)       # summed acceleration per particle
        self.grav_cap = 64        # longest interval (in steps) between potential updates of a level
        self.levels = [Mesh(gas, N=N, L=L, center=(0, 0, 0), level=0, parent=None, **self.mesh_kw)]
        self.offsets = [None]                          # parent-cell offset of each child's corner

    @property
    def root(self):
        return self.levels[0]

    @property
    def finest(self):
        return self.levels[-1]

    # ----------------------------------------------------------- refinement
    def add_level(self, o=None, center=None):
        p = self.finest
        N = self.N
        if o is None:
            o = self._new_offset(p)
        if o is None:
            o = np.full(3, N // 4)
        o = np.asarray(o, int)
        center = p.lo_np + (o + N / 4) * p.dx
        lev = Mesh(self.gas, N=N, L=p.L / 2, center=center, level=len(self.levels), parent=p, **self.mesh_kw)
        lev.init_from_parent(p.E, p.Td, p.N, p.dx, ti.Vector(p.lo_np.astype(np.float32).tolist()))
        p.mark_covered(ti.Vector(o.tolist()), N // 2)
        self.levels.append(lev); self.offsets.append(o)
        return lev

    def _new_offset(self, p):
        """centre the new box on the mass-weighted centre of the dense region
        around the (smoothed) density peak: robust against single noisy cells"""
        N = self.N
        rho = p.rhoc.to_numpy().astype(np.float64)
        sm = rho.copy()
        for ax in range(3):                                   # 3-cell box smoothing
            sm = (np.roll(sm, 1, ax) + sm + np.roll(sm, -1, ax)) / 3.0
        imax = np.array(np.unravel_index(np.argmax(sm), sm.shape))
        r = max(N // 8, 2)
        sl = tuple(slice(max(i - r, 0), min(i + r + 1, N)) for i in imax)
        sub = rho[sl]; w = np.where(sub > 0.3 * sub.max(), sub, 0)
        idx = np.indices(sub.shape).reshape(3, -1)
        cen = (idx * w.reshape(-1)).sum(1) / max(w.sum(), 1e-30) + np.array([s_.start for s_ in sl])
        # keep one parent cell between a box and its parent's edge: the composite radiation
        # solve couples a box's edge cells to the parent cells beside them
        if not np.all(np.isfinite(cen)):
            return None
        return np.clip(np.round(cen + 0.5 - N / 4).astype(int), 1, N // 2 - 1)

    def recenter(self, min_shift=2):
        """Keep the nested boxes on the dense core when it drifts.  For each level
        (coarse to fine) the wanted position is recomputed from its parent's
        density; if it differs from the current one by min_shift parent cells or
        more, or the box no longer fits inside its (moved) parent, the box is
        moved by whole parent cells and its radiation field re-initialised from
        the parent.  The change in radiation energy is booked in the numerical
        tally so the energy budget stays exact.  Returns the levels moved."""
        N = self.N; n = N // 2
        moved = []
        E0 = self.radiation_energy()
        for k in range(1, len(self.levels)):
            p, l = self.levels[k - 1], self.levels[k]
            o_cur = np.round((l.lo_np - p.lo_np) / p.dx).astype(int)
            o_new = self._new_offset(p)
            if o_new is None:                  # density not finite: leave the boxes alone
                continue
            fits = np.all(o_cur >= 1) and np.all(o_cur <= N // 2 - 1)
            if fits and np.abs(o_new - o_cur).max() < min_shift:
                if moved:                      # parent moved but this box still fits: keep it
                    self.offsets[k] = o_cur
                    p.mark_covered(ti.Vector(o_cur.tolist()), n)
                continue
            l.move_to(p.lo_np + (o_new + N / 4) * p.dx)
            l.init_from_parent(p.E, p.Td, p.N, p.dx, ti.Vector(p.lo_np.astype(np.float32).tolist()))
            self.offsets[k] = o_new
            p.mark_covered(ti.Vector(o_new.tolist()), n)
            moved.append(k)
            l.deposit()                        # its density, for placing the next finer box
        if moved:
            self.deposit()
            self._phi_np, self._ext = {}, {}   # potentials must be recomputed in full
            dE = self.radiation_energy() - E0
            self.root.tally[6] += float(dE) / 1e40
        return moved

    def maybe_refine(self):
        """add a level if the Jeans length at the finest peak is under-resolved"""
        f = self.finest
        rho, T, _ = f.smooth_peak()       # block-smoothed: single-cell spikes must not add levels
        if rho <= 0:
            rho, _, _, T, _ = f.stats()
        if rho <= 0:
            return False, np.inf
        cs2 = k_B * max(T, 2.7) / (2.33 * m_H)
        lamJ = np.sqrt(np.pi * cs2 / (G * rho)) / AU
        cells = lamJ / f.dx
        if cells < self.refine_jeans and len(self.levels) < self.max_levels:
            self.add_level()
            return True, cells
        return False, cells

    # --------------------------------------------------------------- passes
    def _lk(self):
        """--lev-loops kernels for the current levels (new ones when the levels change)"""
        key = tuple(id(l) for l in self.levels)
        lk = getattr(self, "_levk", None)
        if lk is None or lk[0] != key:
            lk = self._levk = (key, _LevelKernels(self.levels))
        return lk[1]

    def kick_rungs(self, tau, unit):
        """half kicks of every level (Mesh.kick_rung), one kernel with --lev-loops"""
        tree = self.kick_sums == "tree"
        if self.lev_loops:
            lk = self._lk()
            lk.kick_all_t(tau, unit) if tree else lk.kick_all(tau, unit)
        else:
            for l in self.levels:
                l.kick_rung_t(tau, unit) if tree else l.kick_rung(tau, unit)

    def deposit(self, stats=True, stat_levels=None):
        """mesh mass, particle level labels and (for stat_levels, default all)
        the statistics sums"""
        if self.lev_loops:
            lk = self._lk()
            mask = 0
            if stats:
                for k in range(len(self.levels)):
                    if stat_levels is None or k in stat_levels or self.safe_mode:
                        mask |= 1 << k
            lk.deposit_all(mask)
            return
        for l in self.levels:
            l.deposit()
        for l in self.levels:
            l.assign_levels()
        if stats:
            for k, l in enumerate(self.levels):
                if stat_levels is None or k in stat_levels or self.safe_mode:
                    l.deposit_stats()
        for l in self.levels:
            l.cell_stats()

    def gravity(self, step=None, due_levels=None):
        """Nested potential.  With `step` given, level k is recomputed only every
        min(2^(finest-k), grav_cap) steps (coarse levels change slowly; the step
        size is set by the finest level), reusing its cached outside potential
        in between; finer levels are always updated when a coarser one is.
        Without `step` (start, new level, restart) every level is recomputed."""
        N = self.N
        nl = len(self.levels)
        split = bool(getattr(self, "grav_split", False))
        gsum = self.grav_sum
        if not hasattr(self, "_phi_np"):
            self._phi_np, self._ext = {}, {}
        if not hasattr(self, "_outer"):
            self._outer = {}                     # split: (outside + shell potential, had a child)
        parent_updated = False
        for k, l in enumerate(self.levels):
            if due_levels is not None:          # hierarchical time steps: levels whose step ends now
                due = k in due_levels or k not in self._phi_np or parent_updated
            else:
                interval = 1 if step is None else min(2 ** (nl - 1 - k), self.grav_cap)
                due = step is None or k not in self._phi_np or parent_updated or step % interval == 0
            if not due:
                parent_updated = False
                continue
            if gsum:
                child = k + 1 < nl
                gg = l.green_g()
                sh = fft_conv_g(l.rho_set(k, k) if child else l.rho_set(k), gg, N)
                bx = sh + fft_conv_g(l.rho_set(k + 1), gg, N) if child else sh
                l.phs.from_numpy(sh.astype(np.float32)); l.phb.from_numpy(bx.astype(np.float32))
                l.phi.from_numpy(bx[2:N + 2, 2:N + 2, 2:N + 2].astype(np.float32))   # for other users of phi
                self._phi_np[k] = None
                parent_updated = True
                continue
            if split:
                # this level's own particles in two disjoint parts: the shell (leaf exactly
                # k) and those inside the child box (leaf > k).  The child is handed
                # outside + shell, so nothing is ever subtracted: no float32 cancellation
                # of the core's large potential (an earlier version subtracted a second
                # deposit of the inner particles; its round-off did not cancel: Egrav
                # scattered by 5e36 erg between identical evaluations)
                o = self.offsets[k] if k > 0 else None
                if k > 0 and (parent_updated or k not in self._ext):
                    oc = self._outer.get(k - 1)
                    if oc is not None and oc[1]:
                        self._ext[k] = _interp_child(oc[0], o, N)
                    else:   # parent last solved without a child (level just added): subtract
                        p = self.levels[k - 1]
                        self._ext[k] = _interp_child(self._phi_np[k - 1] - fft_conv_x(p.rho_set(k), p.green(), N), o, N)
                child = k + 1 < nl
                shell = fft_conv_x(l.rho_set(k, k) if child else l.rho_set(k), l.green(), N)
                outer = shell if k == 0 else self._ext[k] + shell
                self._outer[k] = (outer, child)
                phi = outer + fft_conv_x(l.rho_set(k + 1), l.green(), N) if child else outer
            elif self.gpu_gravity and _cp is not None:
                self._gravity_level_gpu(k, l, parent_updated)
                parent_updated = True
                continue
            else:
                if _cp is not None and k - 1 in self._phi_np and isinstance(self._phi_np[k - 1], _cp.ndarray):
                    self._phi_np[k - 1] = _cp.asnumpy(self._phi_np[k - 1])     # flag switched off
                if _cp is not None and isinstance(self._ext.get(k), _cp.ndarray):
                    self._ext[k] = _cp.asnumpy(self._ext[k])
                rho = l.rhoc.to_numpy()
                phi_in = fft_conv(rho, l.green(), N)
                if k == 0:
                    phi = phi_in
                else:
                    if parent_updated or k not in self._ext:
                        p = self.levels[k - 1]; o = self.offsets[k]; n = N // 2
                        rp = p.rhoc.to_numpy(); mask = np.zeros_like(rp)
                        mask[o[0]:o[0] + n, o[1]:o[1] + n, o[2]:o[2] + n] = rp[o[0]:o[0] + n, o[1]:o[1] + n, o[2]:o[2] + n]
                        self._ext[k] = _interp_child(self._phi_np[k - 1] - fft_conv(mask, p.green(), N), o, N)
                    phi = self._ext[k] + phi_in
            self._phi_np[k] = phi
            l.phi.from_numpy(phi.astype(np.float32))
            if l.acc is not None:
                l.grad()
            parent_updated = True

    def _dev(self, name, k):
        d = self.__dict__.setdefault("_devgrids", {})
        if (name, k) not in d:
            d[(name, k)] = _DevGrid(self.N)
        return d[(name, k)]

    def _gravity_level_gpu(self, k, l, parent_updated):
        """--gpu-gravity: the default nested potential of level k (as the host path in
        gravity(): same FFT convolution, same trilinear interpolation of the parent's
        outside potential, mode "nearest"), computed in GPU memory with CuPy"""
        from cupyx.scipy.ndimage import map_coordinates as _cmapc
        N = self.N
        rb = self._dev("rho", k)
        _f2nd(l.rhoc, rb.nd)
        pad = _cp.zeros((2 * N,) * 3, _cp.float32); pad[:N, :N, :N] = rb.cp
        phi_in = _cp.fft.irfftn(_cp.fft.rfftn(pad) * l.green(), s=pad.shape)[:N, :N, :N]
        if k == 0:
            phi = phi_in
        else:
            if parent_updated or k not in self._ext or not isinstance(self._ext[k], _cp.ndarray):
                p = self.levels[k - 1]; o = self.offsets[k]; n = N // 2
                rp = self._dev("rho", k - 1)
                _f2nd(p.rhoc, rp.nd)
                mask = _cp.zeros((2 * N,) * 3, _cp.float32)
                mask[o[0]:o[0] + n, o[1]:o[1] + n, o[2]:o[2] + n] = rp.cp[o[0]:o[0] + n, o[1]:o[1] + n, o[2]:o[2] + n]
                ppar = self._phi_np[k - 1]
                if not isinstance(ppar, _cp.ndarray):
                    ppar = _cp.asarray(ppar, dtype=_cp.float32)
                outside = ppar - _cp.fft.irfftn(_cp.fft.rfftn(mask) * p.green(), s=mask.shape)[:N, :N, :N]
                j = (_cp.arange(N, dtype=_cp.float64) + 0.5) / 2.0 - 0.5
                gr = _cp.meshgrid(o[0] + j, o[1] + j, o[2] + j, indexing="ij")
                self._ext[k] = _cmapc(outside, _cp.stack(gr), order=1, mode="nearest").astype(_cp.float32)
            phi = self._ext[k] + phi_in
        self._phi_np[k] = phi
        pb = self._dev("phi", k)
        pb.cp[...] = phi
        _nd2f(pb.nd, l.phi)
        if l.acc is not None:
            l.grad()

    def grav_gather(self):
        """--grav-levels sum: per-particle acceleration (gas.ag) at the current positions, from
        all levels' fields; call before kicks.  No-op otherwise."""
        if self.grav_sum:
            for k, l in enumerate(self.levels):
                l.grav_gather(1 if k == 0 else 0)

    def kick(self, dt):
        self.grav_gather()
        for l in self.levels:
            l.kick(dt)

    def collide(self, dts):
        R, off = self.random_lattice()
        for l in self.levels:
            l.particle_locals(R, off, self.M)
        self.gas.pair_by_cell(len(self.levels) * self.M ** 3)
        self.gas.collide_pairs(dts, 0, 0.0)

    def kp_setup(self):
        """push the kinetic-pressure parameters and the level cell sizes to the gas"""
        relax = 0.0 if getattr(self, 'kp_scheme', 0) == 2 else self.kp_relax    # SPH: pair viscosity instead
        self.gas.kp_par.from_numpy(np.array([self.kp_rho_on, self.kp_rho_off, relax], np.float32))
        self.gas.kp_req[None] = self.kp_scheme if self.kp_scheme in (1, 2) else 0
        dl = np.zeros(64, np.float32); dl[:len(self.levels)] = [l.dx for l in self.levels]
        self.gas.dx_lev.from_numpy(dl)

    def kp_forces(self, due_levels=None):
        """pressure force and velocity gradient for the kinetic-pressure particles,
        from the levels whose step ends now (coarse to fine; the finest level whose
        interpolation stencil is interior, up to the particle's statistics level)"""
        if not self.kp_on:
            return
        # all levels, every time: a particle takes its pressure from its statistics level,
        # which is often coarser than the levels whose step ends now; a stale pressure
        # force against fresh gravity pumps energy into the core's oscillations
        ks = range(len(self.levels))
        sch = getattr(self, 'kp_scheme', 0)
        self.gas.kp_req[None] = sch if sch in (1, 2) else 0
        if sch == 2:
            if getattr(self, 'sph', None) is None:
                from .sph import KPSPH
                self.sph = KPSPH(self.gas, self.max_levels, self.N, n_ngb=getattr(self, 'kp_ngb', 64))
                self.sph.reach = int(getattr(self, 'sph_reach', 1))          # opt-in --sph-reach
            # free-streaming neighbours that take part (and may switch on): dense enough to matter
            self.sph.rho_rel = min(1e-14, 0.3 * self.kp_rho_off)
            self.sph.use_nl = bool(getattr(self, 'sph_nlist', False))    # opt-in --sph-nlist
            self.sph.use_bal = bool(getattr(self, 'sph_balsara', False))  # opt-in --sph-balsara
            self.sph.relax_passes = int(getattr(self, 'sph_relax', 3))   # --sph-relax (default 3)
            self.sph.compute(self.levels)
            return
        if getattr(self, 'kp_scheme', 0) == 1:
            for k in ks:
                self.levels[k].kp_deposit(); self.levels[k].kp_fields_s1(float(self.kp_nmin))
            self.gas.kp_clear()
            for k in ks:
                self.levels[k].kp_to_particles_s1()
            return
        for k in ks:
            self.levels[k].kp_deposit(); self.levels[k].kp_fields()
        for k in ks:
            self.levels[k].kp_to_particles()

    def collide_levels(self, dts_lev):
        """collisions with a time step per statistics level [s] (0: level not due)"""
        dl = np.zeros(64, np.float32); dl[:len(dts_lev)] = dts_lev
        self.gas.dt_lev.from_numpy(dl)
        R, off = self.random_lattice()
        # only levels whose step ends now: their particles get fresh local density,
        # temperature and collision cells; the others keep theirs and sit out
        if not self.safe_mode:
            self.gas.drop_idle_cells()
        if self.lev_loops:
            lm = 0
            for k in range(len(self.levels)):
                if dts_lev[k] > 0 or self.safe_mode:
                    lm |= 1 << k
            self._lk().locals_all(R, off, self.M, lm)
        else:
            for k, l in enumerate(self.levels):
                if dts_lev[k] > 0 or self.safe_mode:
                    l.particle_locals(R, off, self.M)
        if self.kp_on:
            self.kp_setup()
            self.gas.kp_switch()
            if self.kp_scheme == 2:
                self.gas.kp_switch_fix()
                if self.gas.keep_kp_spin and self.gas.kp_sw_last[1] > 0:     # --kp-spin on, and there are newcomers
                    # sort them by statistics cell (the cells whose mean flow they were given), then put
                    # the collision cells back
                    self.sph.set_levels(self.levels)
                    self.sph.spin_cells()
                    self.gas.pair_by_cell(len(self.levels) * self.N ** 3, nn=False)
                    self.gas.kp_keep_spin()
                    self.sph.spin_cells_back()
        self.gas.pair_by_cell(len(self.levels) * self.M ** 3)
        if self.gas.vc0 is not None:             # --coll-angmom on
            self.gas.save_v()
        self.gas.collide_pairs(0.0, 2, 0.0)
        if self.gas.vc0 is not None:
            self.gas.restore_cell_L()
        if self.kp_on:
            self.gas.kp_collide()

    def thermal_levels(self, dts_lev):
        """heating/cooling of the levels whose step ends now, each with its own step [s]"""
        due = [k for k, d in enumerate(dts_lev) if d > 0]
        for k in due:
            self.levels[k].thermal(float(dts_lev[k]))
        for k in due:
            self.levels[k].apply_thermal()
        self.spread_dust_emission(due)

    def level_timesteps(self, cfl, ff_frac, which=None):
        """time step each level allows on its own (uncovered) cells and particles [yr]:
        Courant condition with its cell size, and a fraction of the free-fall time
        at its densest own particle.  `which`: only these levels (others: inf)."""
        out = []
        for k, l in enumerate(self.levels):
            if which is not None and k not in which:
                out.append(np.inf); continue
            rho, Tm, vm = l.leaf_stats(self.robust_dt)
            if rho <= 0 and vm <= 0:
                out.append(np.inf); continue
            if self.robust_dt and l.last_vgas > 0:   # vm already includes the sound speed
                dt = cfl * l.dx * AU / max(vm * 1e5, 1e3)
            else:
                cs = np.sqrt(5 / 3 * k_B * max(Tm, 10.0) / (2.33 * m_H))
                dt = cfl * l.dx * AU / (vm * 1e5 + cs)
            if rho > 0:
                dt = min(dt, ff_frac * np.sqrt(3 * np.pi / (32 * G * rho)))
            out.append(dt / yr)
        # SPH kinetic pressure: Courant condition of each particle's kernel, cfl h / v_sig
        if self.kp_on and getattr(self, 'kp_scheme', 0) == 2 and getattr(self, 'sph', None) is not None:
            dtl = self.sph.level_dt()
            for k in range(len(out)):
                if (which is None or k in which) and dtl[k] < 1e29:
                    out[k] = min(out[k], cfl * float(dtl[k]) / 0.2109495)   # AU/(km/s) -> yr
        return out

    @staticmethod
    def rungs(dts, max_rung):
        """rung of each level: its step is dt_fine * 2^rung, with dt_fine the smallest
        level step.  Rungs never grow towards finer levels and grow by at most one
        per level outwards, so particles crossing a level boundary meet a step at
        most twice their own."""
        dts = np.asarray(dts, float)
        fin = np.isfinite(dts)
        dtf = float(dts[fin].min()) if fin.any() else 1.0
        s = np.where(fin, np.floor(np.log2(np.maximum(dts, dtf) / dtf + 1e-12)), max_rung).astype(int)
        s = np.clip(s, 0, max_rung)
        for k in range(1, len(s)):                      # finer levels: no larger rung
            s[k] = min(s[k], s[k - 1])
        for k in range(len(s) - 1, 0, -1):              # coarser: at most one more than the finer
            s[k - 1] = min(s[k - 1], s[k] + 1)
        return dtf, s

    def random_lattice(self):
        """random rotation (uniform quaternion) and shift for the collision lattice"""
        import os
        if os.environ.get("STARSIM_NOROT"):
            return ti.Matrix(np.eye(3, dtype=np.float32).tolist()), ti.Vector([0.0, 0.0, 0.0])
        q = self._rng.normal(size=4); q /= np.linalg.norm(q)
        a, b, c, d = q
        R = np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                      [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                      [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]], np.float32)
        return ti.Matrix(R.tolist()), ti.Vector(self._rng.random(3).astype(np.float32).tolist())

    def thermal(self, dts):
        for l in self.levels:
            l.thermal(dts)
        for l in self.levels:
            l.apply_thermal()
        self.spread_dust_emission(range(len(self.levels)))

    def spread_dust_emission(self, stat_levels):
        """put the dust emission of the statistics cells of these levels into the
        radiation field, spread over each statistics cell's volume (on optically
        thin levels it escapes)"""
        if not self.root.rad_on:
            return
        for s in stat_levels:
            ls = self.levels[s]
            lo = ti.Vector(ls.lo_np.astype(np.float32).tolist())
            for l in self.levels[s:]:
                l.add_spread(ls.sgd, lo, float(ls.dx), ls.N, 1 if l.level < self.k_thick else 0)

    def shell_tau(self):
        """Optical depth through each level's shell (the part of its box outside
        the next finer box), from the shell's mass assuming rho ~ r^-2 between
        the two box half-widths: Sigma = M / (4 pi r_in r_out), with each cell's
        mass weighted by the combined opacity kappa(rho, T) of that cell.  Using the mass
        instead of rays through cells keeps it right when the shell's cells are
        sparsely sampled by particles."""
        out = []
        nl = len(self.levels)
        for j, l in enumerate(self.levels):
            M, Mk = (float(v) for v in l.shell_stats())
            if M <= 0:
                out.append(0.0); continue
            r_out = 0.5 * l.L * AU
            r_in = 0.5 * self.levels[j + 1].L * AU if j + 1 < nl else 0.25 * l.dx * AU
            # tau = sum over cells of kappa(rho_cell, T_cell) * m_cell / (4 pi r_in r_out)
            out.append(Mk * 1.98847e33 / (4 * np.pi * r_in * r_out))
        return out

    def restrict_all(self):
        for k in range(len(self.levels) - 1, 0, -1):
            self.levels[k].restrict_to(self.levels[k - 1].E, ti.Vector(self.offsets[k].tolist()))

    def radiation(self, dts):
        """Radiation, coarse to fine, on the optically thick part only.

        Levels whose region (outside the next finer box) has optical depth below
        tau_thin to the outside are optically thin: light crosses them in far less
        than a step, so they get the free-streaming field E_bg + L/(4 pi r^2 c)
        with L the luminosity leaving the thick region, and the dust emission in
        them escapes at once.  The thick levels are solved implicitly; the top
        one takes its boundary values from the thin field and what crosses that
        boundary is tallied as escaped.  Below the top, each child is rescaled to
        what its parent's solve put in the covered region plus the gas exchange
        inside it, so energy is conserved across the interfaces exactly."""
        self.restrict_all()
        nl = len(self.levels)
        # optical depth of each level's uncovered shell along axis rays from the centre
        o = self.finest.center
        seg = self.shell_tau()
        tau_out = np.concatenate([[0.0], np.cumsum(seg)])          # tau_out[k]: outside box k
        k = 0
        for kk in range(1, nl):
            if tau_out[kk] < self.tau_thin:
                k = kk
        # levels changing between thin and thick: keep the energy budget exact
        for j, l in enumerate(self.levels):
            was_thin = j < self.k_thick; now_thin = j < k
            if was_thin and not now_thin:        # analytic field becomes counted energy
                l.tally[2] -= float(l.excess_E())
            if now_thin and not was_thin:        # counted energy leaves as free-streaming light
                l.tally[2] += float(l.excess_E())
        self.k_thick = k
        for j in range(k):
            self.levels[j].set_thin(float(self.L_out), float(o[0]), float(o[1]), float(o[2]))
        levs = self.levels[k:]
        for j, l in enumerate(levs):
            l.bc_vac[None] = 1 if j == 0 else 0      # the top thick level radiates into free space
        t0 = [l.tally.to_numpy() for l in levs]
        U0 = sum(l.sum_E_unc() for l in levs)
        its = self._composite_solve(levs, dts)
        if its is None:
            print("  warning: radiation solve did not converge (non-finite values); "
                  "radiation field kept from the previous solve, no exchange this time", flush=True)
            self.restrict_all()
            return 0
        for l in levs:
            l.fld_exchange(dts)
        t1 = [l.tally.to_numpy() for l in levs]
        U1 = sum(l.sum_E_unc() for l in levs)
        dq = sum(b_[3] - a_[3] for a_, b_ in zip(t0, t1))         # gas -> radiation
        dcl = sum(b_[6] - a_[6] for a_, b_ in zip(t0, t1))        # numerical clamps
        desc = sum(b_[2] - a_[2] for a_, b_ in zip(t0, t1))       # escape as tallied at the boundary
        # escape from the thick region = what it held + what the gas gave it + clamps -
        # what it holds now: exact even where the iterative solve is not fully converged
        esc = U0 + dq + dcl - U1
        levs[0].tally[2] += float(esc - desc)
        self.L_out = max(float(esc) * 1e40 / dts, 0.0) / 1e40
        if os.environ.get("STARSIM_DEBUG"):
            print(f"   [dbg] composite: levels {k}-{nl - 1} its {its} U0 {U0:.3e} U1 {U1:.3e} gas->rad {dq:.3e} "
                  f"escaped {esc:.3e} clamps {dcl:.3e}")
        # restrict all the way down, so thin levels' covered cells (used for dust
        # temperatures where particles are sparse) hold the solved field
        for j in range(nl - 1, 0, -1):
            self.levels[j].restrict_to(self.levels[j - 1].E, ti.Vector(self.offsets[j].tolist()))
        _dbg = os.environ.get("STARSIM_DEBUG")
        if _dbg:
            c0 = [l.tally.to_numpy()[6] for l in self.levels]
            print("   [dbg] clamp after solves:", [f"{c:.2e}" for c in c0])
        for l in self.levels[k:]:
            l.apply_rad()
        for l in self.levels:
            l.apply_dEq()
        if _dbg:
            print("   [dbg] clamp change in apply_dEq:", [f"{l.tally.to_numpy()[6]-c:.2e}" for l, c in zip(self.levels, c0)], "k_thick", k)
        return its

    def _composite_solve(self, levs, dts, maxit=2000, check=8):
        """One preconditioned CG solve over the uncovered cells of all thick levels
        (Newton passes re-linearise the gas coupling, see Mesh.fld_setup).  The CG
        scalars live on the device (field S); the host reads the convergence measure
        only every `check` iterations.  Returns the total iteration count."""
        if self.fast_radiation:
            # all thick levels in one set of arrays: a few kernels per iteration (radpack.py)
            from .radpack import PackedSolver
            from . import grid as _g
            ps = getattr(self, "_packed", None)
            opts = dict(fused=self.rad_fused, precond=self.rad_precond,
                        mg_sweeps=self.rad_mg[0], mg_coarse=self.rad_mg[1], mg_omega=self.rad_mg[2],
                        sums=self.rad_sums,
                        vec_fp=ti.f64 if (self.rad_cg64 and self.rad_precond != "mg") else None,
                        lean=self.rad_lean)
            want = (self.rad_fused, self.rad_precond, tuple(self.rad_mg), self.rad_sums, opts["vec_fp"] or _g.RAD_FP,
                    bool(self.rad_lean))
            if ps is not None and (ps.fused, ps.precond, (ps.mg_sweeps, ps.mg_coarse, ps.mg_omega),
                                   ps.sums, ps.vfp, ps.lean_req) != want:
                ps.release(); ps = self._packed = None       # solver options changed
            if ps is None or ps.L < len(levs):
                # arrays for the thick levels plus two more; rebuilt (old ones freed) when
                # more levels become thick.  (Sized for all max_levels until 3 Dec: ~290 MB
                # at 20 levels, after which the next refinement level failed to allocate.)
                if ps is not None:
                    ps.release()
                ps = self._packed = PackedSolver(self.N, len(levs) + 2, _g.RAD_FP, **opts)
            return ps.solve(self, levs, dts, maxit=maxit, check=check)
        for l in levs:
            l.ensure_cg()                      # default solver: its work arrays, made on first use
        if not hasattr(self, "_S"):
            self._S = ti.field(ti.f64, 8)
        S = self._S
        ref = levs[0].dx_cm
        sc = [l.dx_cm / ref for l in levs]
        kD = dts / ref ** 2
        kvac = dts * 0.5 * c / ref
        newton = levs[0].newton
        par = [None] + [(levs[j - 1], sc[j - 1]) for j in range(1, len(levs))]
        lops = [ti.Vector(p.lo_np.astype(np.float32).tolist()) for p in levs]

        def matvec(xname, outname, diag_only=0):
            for j, l in enumerate(levs):
                l.c_matvec(getattr(l, xname), getattr(l, outname), dts, sc[j], 1 if j == 0 else 0,
                           kD, kvac, diag_only)
            for j in range(1, len(levs)):
                l = levs[j]; p, sp = par[j]
                l.c_interface(getattr(l, xname), getattr(l, outname), getattr(p, xname), getattr(p, outname),
                              p.Dc, p.N, p.dx, lops[j - 1], sc[j], sp, kD, diag_only)

        def true_resid(restart):
            # r = b - A x, z = r / diag, S[0] = r.z ; on a (re)start also p = z.  Between
            # restarts the directions p are kept: only the drifted residual is replaced.
            matvec("cg_x", "cg_Ap")
            _s_clear(S)
            for l in levs:
                l.c_resid()
                l.d_precond(S)
                if restart:
                    l.copy(l.cg_z, l.cg_p)

        def rel():
            Ef = levs[0].Efloor()
            for l in levs:
                l.d_rel(S, Ef)
            return float(S[3])

        total = 0
        for npass in range(newton + 1):
            for l in levs:
                l.fld_setup(dts, npass)
            for j, l in enumerate(levs):
                l.c_rhs(sc[j], 1 if j == 0 else 0, kvac)
            matvec("cg_x", "diag", diag_only=1)
            if npass == 0:
                for l in levs:
                    l.c_init()
            true_resid(True)
            it = 0
            r = rel()
            fails = 0
            while it < maxit and not (r <= levs[0].rtol):
                if not np.isfinite(r):
                    # something overflowed: restart this pass from the field before the solve
                    fails += 1
                    if fails > 1:
                        return None                 # give up: caller keeps the old field
                    for l in levs:
                        l.c_init()
                    true_resid(True); r = rel()
                    continue
                if self.safe_mode:
                    it += self._cg_host_iters(levs, matvec, check)
                else:
                    for _ in range(check):
                        matvec("cg_p", "cg_Ap")
                        for l in levs:
                            l.d_dot_pAp(S)
                        for l in levs:
                            l.d_update(S)
                        for l in levs:
                            l.d_newdir(S)
                        _s_roll(S)
                        it += 1
                rz_rec = float(S[0])
                true_resid(False)                   # residual replacement
                rz_t = float(S[0])
                # restart the search directions when the recursive residual had drifted
                # (as the earlier solver did): without it CG can run away and overflow
                if not np.isfinite(rz_t) or abs(rz_t - rz_rec) > 1e-3 * abs(rz_t):
                    for l in levs:
                        l.copy(l.cg_z, l.cg_p)
                r = rel()
            total += it
            if npass < newton:
                for l in levs:
                    l.newton_change[None] = 0.0
                for l in levs:
                    l.newton_update(dts)
                ch = max(float(l.newton_change[None]) for l in levs)
                if ch < 0.01 and not self.safe_mode:   # linearisation point barely moved: done
                    break
        for l in levs:
            l.c_store()
        return total

    def _cg_host_iters(self, levs, matvec, check):
        """`check` CG iterations with the scalars on the host (the loop that ran in
        be_500k_v2): slower (a host wait per level and dot product) but proven"""
        S = self._S
        rz = float(S[0])
        for _ in range(check):
            matvec("cg_p", "cg_Ap")
            pAp = sum(l.dot(l.cg_p, l.cg_Ap) for l in levs)
            if not pAp > 0:
                break
            alpha = rz / pAp
            rz_new = sum(l.c_update(alpha) for l in levs)
            beta = rz_new / max(rz, 1e-300)
            for l in levs:
                l.c_newdir(beta)
            rz = rz_new
        S[0] = rz
        return check

    def speed_report(self):
        """fastest particle vs typical particles vs the gas's signal speed, in the
        finest level's own region [km/s]"""
        l = self.finest
        g = self.gas; n = g.n[None]
        lev = g.lev_leaf.to_numpy()[:n]; w = (lev == len(self.levels) - 1) & (g.m.to_numpy()[:n] > 0)
        if w.sum() < 10:
            return ""
        v = np.linalg.norm(g.v.to_numpy()[:n][w], axis=1)
        l.leaf_stats()
        return (f"finest level speeds [km/s]: fastest particle {v.max():.1f}, 99.9% {np.percentile(v, 99.9):.1f}, "
                f"median {np.median(v):.2f}, gas bulk+sound "
                + (f"{l.last_vgas:.2f}" if l.last_vgas > 0 else "n/a (no cell with 4+ particles)")
                + f" ({w.sum()} particles)")

    # -------------------------------------------------------------- numbers
    def tally(self):
        return sum(l.tally.to_numpy() for l in self.levels) * 1e40

    def radiation_energy(self):
        return sum(l.radiation_energy(thin=(l.level < self.k_thick)) for l in self.levels)

    def potential_energy(self):
        if self.grav_sum:
            return sum(l.potential_energy_sum() for l in self.levels) * M_sun * (AU / yr) ** 2
        return sum(l.potential_energy() for l in self.levels) * M_sun * (AU / yr) ** 2

    def peak(self):
        """density, temperature, dust temperature at the finest well-sampled peak"""
        for l in reversed(self.levels):
            rho, T, Td = l.smooth_peak()
            if rho > 0:
                return rho, T, Td, l
        for l in reversed(self.levels):
            rho, _, _, T, Td = l.stats()
            if rho > 0:
                return rho, T, Td, l
        return 0.0, 0.0, 0.0, self.root

    def timestep(self, cfl, ff_frac):
        """global step: Courant condition on every level (its own cell size,
        fastest particle and sound speed) and a fraction of the free-fall time"""
        dt = np.inf; rho_max = 0.0
        for l in self.levels:
            rho, Tm, vm, _, _ = l.stats()
            cs = np.sqrt(5 / 3 * k_B * max(Tm, 10.0) / (2.33 * m_H))
            dt = min(dt, cfl * l.dx * AU / (vm * 1e5 + cs))
            rho_max = max(rho_max, rho)
        dt_ff = ff_frac * np.sqrt(3 * np.pi / (32 * G * max(rho_max, 1e-30)))
        return float(min(dt, dt_ff) / yr)

    # ----------------------------------------------------------- save/load
    def state(self):
        d = dict(n_levels=len(self.levels), k_thick=self.k_thick, L_out=self.L_out)
        for k, l in enumerate(self.levels):
            d[f"L{k}_E"] = l.E.to_numpy(); d[f"L{k}_Td"] = l.Td.to_numpy(); d[f"L{k}_tally"] = l.tally.to_numpy()
            if k > 0:
                d[f"L{k}_o"] = np.asarray(self.offsets[k])
        return d

    def load(self, st):
        n = int(st["n_levels"])
        self.k_thick = int(st["k_thick"]) if "k_thick" in st else 0
        self.L_out = float(st["L_out"]) if "L_out" in st else 0.0
        for k in range(1, n):
            self.add_level(o=st[f"L{k}_o"])
        for k, l in enumerate(self.levels):
            l.E.from_numpy(st[f"L{k}_E"]); l.Td.from_numpy(st[f"L{k}_Td"]); l.tally.from_numpy(st[f"L{k}_tally"])
