"""DSMC gas particles on the GPU (Taichi).

Each simulated particle is a parcel of gas carrying
  v      molecular velocity [km/s]           (its spread *is* the temperature)
  e      rotational+vibrational energy [(km/s)^2 per gram]
  f2     fraction of H nuclei bound in H2
  fi     fraction of H nuclei ionised
  m      parcel mass [M_sun]
Collisions between parcels (Maxwell-molecule model: collision probability
independent of relative speed) exchange energy between relative translation
and internal modes with the Larsen-Borgnakke scheme using temperature-dependent
internal degrees of freedom taken from the H2 partition function.  Chemistry
(H2 <-> 2H, H <-> p+e) relaxes each colliding pair toward the equilibrium set
by detailed balance at the pair's own collision temperature, with forward rate
coefficients as inputs.  Pressure, temperature, gamma and the composition are
then *measured* from the particles.

Units inside kernels: velocity km/s, specific energy (km/s)^2, time s,
density g/cm^3.
"""
import numpy as np
import taichi as ti
from . import microphysics as mp
from .constants import k_B, m_H, D_H2, chi_H, X_DEF, Y_DEF, G, M_sun, AU

KMS2 = 1e10                      # erg/g per (km/s)^2
SCAN_B = 512                     # cells per block in the prefix sum
SCAN_T = 4                       # --cell-scan tiled: cells per thread (GTX 1050: 4 fastest of 2/4/8/16/32)
SCAN_TOP = 4096                  # --cell-scan tiled: the top level is scanned by one thread
NN_MAX = 512                     # near-neighbour pairing sorts cells up to this many particles
NMAX_COLL = 3                    # collisions beyond this per pair per step are redundant


@ti.data_oriented
class Gas:
    def __init__(self, n_max, X=X_DEF, Y=Y_DEF, sigma=2e-15, z_rot=5.0, ortho_para="frozen",
                 chemistry=True):
        self.n_max = n_max
        self.exact_rounding = False       # --exact-rounding on: random directions and rescales in f64 (set before kernels compile)
        self.n = ti.field(ti.i32, ())
        self.v = ti.Vector.field(3, ti.f32, n_max)
        self.x = ti.Vector.field(3, ti.f32, n_max)
        # --compensated-drift (opt-in, 7 Dec): the part of each drift that float32 rounding of x
        # dropped [AU]; added back at the next drift.  Zero (unused) when the flag is off.
        self.xr = ti.Vector.field(3, ti.f32, n_max)
        self.eesc = None                            # --compensated-drift: energy of particles leaving the box (f64, made on first use)
        self.e = ti.field(ti.f32, n_max)
        self.f2 = ti.field(ti.f32, n_max)
        self.fi = ti.field(ti.f32, n_max)
        self.m = ti.field(ti.f32, n_max)
        self.rad = ti.field(ti.f32, n_max)          # cumulative energy radiated [(km/s)^2 * M_sun]
        self.key = ti.field(ti.i64, n_max)
        self.perm = ti.field(ti.i32, n_max)
        self.rho_p = ti.field(ti.f32, n_max)        # local density at particle [g/cm^3]
        self.T_p = ti.field(ti.f32, n_max)          # local (cell) temperature used for internal DOF
        self.lev_leaf = ti.field(ti.i32, n_max)     # finest refinement level whose box contains the particle
        self.lev_stat = ti.field(ti.i32, n_max)     # level whose cell is used for collisions/thermal statistics
        self.dEr = ti.field(ti.f32, n_max)          # energy handed to radiation this step [erg / 1e40]
        self.dEq = ti.field(ti.f32, n_max)          # energy the radiation gave the particle this step [erg / 1e40]
        # collision pairing by counting sort over cells (a few GPU jobs instead of a full sort)
        self.cell = ti.field(ti.i32, n_max)         # collision cell of each particle (-1 = none)
        self.sorted = ti.field(ti.i32, n_max)
        # position of each particle inside its collision cell as a Morton key on an 8^3
        # sub-lattice (x1024, plus a random tie-break): sorting a cell by it and pairing
        # neighbours in that order makes collision partners near neighbours
        self.subk = ti.field(ti.i32, n_max)
        self.nn_pair = False
        # ---- kinetic-pressure mode (dense gas, see Hierarchy.kp_forces) ----
        # kp = 1: the particle moves with its bulk velocity v only; its random
        # (thermal) velocity w does not move it.  The momentum flux of all particles,
        # Pi = sum m [(v - u)(v - u) + w w] / V, is summed on the mesh and pushes the
        # bulk motion with -div(Pi)/rho; a velocity gradient stretches w
        # (dw/dt = -(w . grad) u).  No energy passes between particles, so the
        # particle method's artificial heat conduction is gone.
        self.w = ti.Vector.field(3, ti.f32, n_max)
        self.kp = ti.field(ti.f32, n_max)             # 1.0: kinetic-pressure particle
        self.kp_ok = ti.field(ti.i8, n_max)           # mesh scheme 1: some level measures this particle's pressure reliably
        self.kp_req = ti.field(ti.i32, ())            # 1: kinetic pressure only where kp_ok (mesh scheme 1); 2: SPH pressure
        self.rho_k = ti.field(ti.f32, n_max)          # SPH density of kinetic-pressure particles [g/cm^3]
        self.kp_sw = ti.field(ti.i8, n_max)           # SPH: switched on in the last kp_switch
        self.kp_sw_E = ti.field(ti.f64, 2)            # SPH switch-on: energy dropped, random energy of the newcomers
        self.vkp = ti.Vector.field(3, ti.f32, n_max)  # SPH: bulk velocity when the pressure force was computed
        self.akp = ti.Vector.field(3, ti.f32, n_max)  # -div(Pi)/rho at the particle [(km/s)^2/AU]
        self.gkp = ti.Matrix.field(3, 3, ti.f32, n_max)   # d u_a / d x_b [(km/s)/AU]
        self.ekp = ti.field(ti.f32, n_max)             # -div(Pi.u)/rho at the particle [(km/s)^3/AU]
        self.ubar = ti.Vector.field(3, ti.f32, n_max)  # mean flow of the statistics cell [km/s]
        self.dx_lev = ti.field(ti.f32, 64)            # cell size per level [AU]
        self.kp_R = ti.field(ti.f64, ())              # energy to return to the thermal motion
        self.kp_Rp = ti.field(ti.f64, 5)              # diagnostics: kick booking, relaxation, switching, pressure-flux energy, gravity work
        self.kpart = ti.field(ti.f64, 5 * 65536)      # --kick-sums tree: per-thread ledger totals (grid.KS_TT threads)
        self.coll_fix = ti.field(ti.f64, 2)           # --exact-rounding: pair-energy rounding returned (sum, sum of |.|) [M_sun (km/s)^2]
        self.kp_par = ti.field(ti.f32, 3)             # rho_on, rho_off [g/cm^3], relaxation
        self.kp_rsplit = ti.field(ti.f32, ())         # --kp-split-rho: kp_msplit acts only above this density
        self.kvo = None                               # --kp-spin on: velocity before the switch (enable_kp_spin)
        self.keep_kp_spin = False
        self.kp_msplit = ti.field(ti.f32, ())         # kinetic-pressure gas: split down to this mass [M_sun] (0: off)
        self.kp_lev = ti.field(ti.i32, ())            # 1: pressure from the leaf (gravity) level, 0: statistics level
        self.pa = ti.field(ti.i32, n_max // 2 + 1)
        self.pb = ti.field(ti.i32, n_max // 2 + 1)
        self.npair = ti.field(ti.i32, ())
        # hierarchical time steps: each particle steps dt_fine * 2^rung; each level k has
        # rung s_lev[k]; collisions in a level's statistics cells use dt_lev[k] (0 = not due)
        self.rung = ti.field(ti.i32, n_max)
        self.s_lev = ti.field(ti.i32, 64)
        self.dt_lev = ti.field(ti.f32, 64)
        self.ncell_cap = 0
        self.cell_scan = "blocks"                   # --cell-scan tiled (opt-in, 8 Dec)
        self.scan_aux = None
        self.pair_fix = False                       # --pair-fix on (opt-in, 14 Dec): no pairs from stale list entries (set before kernels compile)
        self.vc0 = None                             # --coll-angmom on (opt-in, 14 Dec): velocities before the collisions
        self._step_seed = 1
        self.X, self.Y = X, Y
        self.sigma = sigma                          # collision cross-section [cm^2]
        self.z_rot = z_rot                          # collisions per internal-energy exchange
        self.chem_on = 1 if chemistry else 0
        # numerical conduction limiter (0 = off): a pair a distance d apart collides at
        # most at the rate coll_f * <g> / d, so heat and momentum cannot hop a whole
        # collision cell every (tiny) time step; set from the run's --low-conduction
        self.coll_f = ti.field(ti.f32, ())
        self.ortho_para = ortho_para                # H2 spin mix of the heat capacity (--h2-spin)
        t = mp.build_tables(ortho_para=ortho_para)
        self.tn = t["n"]; self.tlog0 = t["logT0"]; self.tdl = t["dlogT"]
        self.tab = ti.field(ti.f32, (5, self.tn))
        arr = np.stack([t["E_h2"] / k_B, t["lnKd"], t["lnKi"], t["lnkr"], t["lnki"]]).astype(np.float32)
        self.tab.from_numpy(arr)
        # equilibrium composition table: ln f2_eq and ln fi_eq on (ln T, ln n_H)
        self.eqT0, self.eqT1, self.eqNT = np.log(2.0), np.log(3e6), 384
        self.eqn0, self.eqn1, self.eqNn = np.log(1e-2), np.log(1e26), 224
        lT = np.linspace(self.eqT0, self.eqT1, self.eqNT); ln = np.linspace(self.eqn0, self.eqn1, self.eqNn)
        TT, NN = np.meshgrid(np.exp(lT), np.exp(ln), indexing="ij")
        f2e, fie = mp.equilibrium_fractions((NN * m_H / X).ravel(), TT.ravel(), X)
        f2e = f2e.reshape(TT.shape); fie = fie.reshape(TT.shape)
        self.eqtab = ti.field(ti.f32, (2, self.eqNT, self.eqNn))
        self.eqtab.from_numpy(np.stack([np.log(np.maximum(f2e, 1e-35)),
                                        np.log(np.maximum(fie, 1e-35))]).astype(np.float32))
        # composition constants (per gram)
        self.nH_g = X / m_H                                   # H nuclei per gram
        self.nHe_g = Y / (4 * m_H)
        self.eD = 0.5 * D_H2 * self.nH_g / KMS2               # energy per gram to dissociate all H2
        self.eI = chi_H * self.nH_g / KMS2                    # energy per gram to ionise all H
        self.kmH = k_B / m_H / KMS2                           # k/m_H in (km/s)^2 per K

    # ------------------------------------------------------------------ tables
    @ti.func
    def tab_at(self, row, T):
        u = (ti.log(ti.max(T, 2.0)) - self.tlog0) / self.tdl
        u = ti.min(ti.max(u, 0.0), self.tn - 1.001)
        i = ti.cast(ti.floor(u), ti.i32); fr = u - i
        return self.tab[row, i] * (1 - fr) + self.tab[row, i + 1] * fr

    @ti.func
    def npg(self, f2, fi):
        """particles per gram / (1/m_H): i.e. 1/mu"""
        return self.X * (0.5 * f2 + (1 - f2 - fi) + 2 * fi) + self.Y / 4

    @ti.func
    def zeta(self, T, f2, fi):
        """effective internal degrees of freedom per molecule of the mixture"""
        Eint = self.tab_at(0, T)                   # per H2 molecule, in K
        return 2.0 * (self.X * 0.5 * f2 * Eint) / (self.npg(f2, fi) * ti.max(T, 1.0))

    # ------------------------------------------------------------ random draws
    @ti.func
    def gamma_rv(self, a):
        # Marsaglia-Tsang; for a<1 use the boost U^(1/a)
        boost = 1.0
        aa = a
        if aa < 1.0:
            boost = ti.pow(ti.random(ti.f32) + 1e-12, 1.0 / ti.max(aa, 1e-3))
            aa = aa + 1.0
        d = aa - 1.0 / 3.0; cc = 1.0 / ti.sqrt(9.0 * d)
        out = 0.0
        for _ in range(64):
            xg = ti.randn(ti.f32); vg = 1.0 + cc * xg
            if vg > 0:
                vg = vg * vg * vg; u = ti.random(ti.f32)
                if ti.log(u + 1e-30) < 0.5 * xg * xg + d - d * vg + d * ti.log(vg):
                    out = d * vg
                    break
        return out * boost

    @ti.func
    def beta_rv(self, a, b):
        x = self.gamma_rv(a); y = self.gamma_rv(b)
        return x / ti.max(x + y, 1e-30)

    @ti.func
    def sqrt_ratio(self, a, b):
        """sqrt(a / b) as an f32 factor for energy rescales (w *= sqrt(E1/E0)).  Default: f32
        (the original; with the GPU's fast math the rescaled energy is 2e-8 low on
        average).  exact_rounding: the ratio and root in f64, rounded once."""
        r = ti.cast(0.0, ti.f32)
        if ti.static(self.exact_rounding):
            r = ti.cast(ti.sqrt(ti.cast(a, ti.f64) / ti.cast(b, ti.f64)), ti.f32)
        else:
            r = ti.sqrt(a / b)
        return r

    @ti.func
    def iso(self):
        """random unit vector.  Default (the original): built in f32; with the GPU's fast
        sin/cos its squared length averages 1 - 9.8e-8, so every w = |w| iso() loses that
        fraction of the energy (2 Dec night: the kinetic-pressure collisions alone lost
        ~1.3e37 erg/yr this way in be_500k_sph2).  exact_rounding (--exact-rounding on): built in f64 and
        rounded per component: mean squared length 1 +- 1e-11."""
        if ti.static(self.exact_rounding):
            cz = 2.0 * ti.random(ti.f64) - 1.0; ph = 6.283185307179586 * ti.random(ti.f64)
            s = ti.sqrt(ti.max(0.0, 1.0 - cz * cz))
            return ti.Vector([ti.cast(s * ti.cos(ph), ti.f32), ti.cast(s * ti.sin(ph), ti.f32), ti.cast(cz, ti.f32)])
        else:
            cz = 2.0 * ti.random(ti.f32) - 1.0; ph = 6.2831853 * ti.random(ti.f32)
            s = ti.sqrt(ti.max(0.0, 1.0 - cz * cz))
            return ti.Vector([s * ti.cos(ph), s * ti.sin(ph), cz])

    # --------------------------------------------------------------- chemistry
    @ti.func
    def equilibrium(self, nH, T):
        """(f2_eq, fi_eq) from detailed balance at T, H-nucleus density nH,
        by bilinear interpolation of a precomputed table (exact solve below)."""
        u = (ti.log(ti.max(T, 2.0)) - self.eqT0) / (self.eqT1 - self.eqT0) * (self.eqNT - 1)
        w = (ti.log(ti.max(nH, 1e-2)) - self.eqn0) / (self.eqn1 - self.eqn0) * (self.eqNn - 1)
        u = ti.min(ti.max(u, 0.0), self.eqNT - 1.001); w = ti.min(ti.max(w, 0.0), self.eqNn - 1.001)
        i = ti.cast(ti.floor(u), ti.i32); j = ti.cast(ti.floor(w), ti.i32); fu = u - i; fw = w - j
        out = ti.Vector([0.0, 0.0])
        for r in ti.static(range(2)):
            a = self.eqtab[r, i, j] * (1 - fu) + self.eqtab[r, i + 1, j] * fu
            b = self.eqtab[r, i, j + 1] * (1 - fu) + self.eqtab[r, i + 1, j + 1] * fu
            out[r] = ti.min(ti.exp(a * (1 - fw) + b * fw), 1.0)
        return out[0], out[1]

    @ti.func
    def equilibrium_exact(self, nH, T):
        """(f2_eq, fi_eq) from detailed balance at T, H-nucleus density nH."""
        lnKd = self.tab_at(1, T); lnKi = self.tab_at(2, T); lnn = ti.log(nH)
        lo = -80.0; hi = 0.0
        for _ in range(32):
            la = 0.5 * (lo + hi)
            t2 = ti.min(ti.log(2.0) + 2 * la + lnn - lnKd, 60.0)
            t3 = ti.min(0.5 * (lnKi + la - lnn), 60.0)
            f = ti.exp(la) + ti.exp(t2) + ti.exp(t3) - 1.0
            if f < 0: lo = la
            else: hi = la
        la = 0.5 * (lo + hi)
        f2 = ti.min(ti.exp(ti.min(ti.log(2.0) + 2 * la + lnn - lnKd, 0.0)), 1.0)
        fi = ti.min(ti.exp(ti.min(0.5 * (lnKi + la - lnn), 0.0)), 1.0)
        return f2, fi

    @ti.func
    def logaddexp(self, a, b):
        mx = ti.max(a, b)
        return mx + ti.log(1.0 + ti.exp(ti.min(a, b) - mx))

    @ti.func
    def chem_e(self, f2, fi):
        return self.eD * (1 - f2 - fi) + (self.eD + self.eI) * fi

    @ti.func
    def energy_consistent_T(self, f2i, fii, f2j, fij, wi, wj, nH, Tl, Eth):
        """Temperature T* at which the pair, brought to chemical equilibrium,
        conserves energy.  Thermal energy scales as T times the heat-capacity
        coefficient A, so T* = Tl (Eth - dE(T*)) / Eth * A(Tl, now) / A(T*, after).
        Solved by bisection; prevents the whole box from over-shooting when it
        reacts in one step."""
        ui = self.npg(f2i, fii); uj = self.npg(f2j, fij)
        A0 = 1.5 * wi * wj * (ui + uj) + 0.5 * wi * self.zeta(Tl, f2i, fii) * ui + 0.5 * wj * self.zeta(Tl, f2j, fij) * uj
        c0 = wi * self.chem_e(f2i, fii) + wj * self.chem_e(f2j, fij)
        lo = ti.log(Tl) - 5.0; hi = ti.log(Tl) + 5.0
        for _ in range(18):
            lt = 0.5 * (lo + hi); T = ti.exp(lt)
            a2, ai = self.equilibrium(nH, T)
            ua = self.npg(a2, ai)
            A1 = 1.5 * wi * wj * 2 * ua + 0.5 * self.zeta(T, a2, ai) * ua
            dE = c0 * 0 + (self.chem_e(a2, ai) - c0)
            rhs = Tl * ti.max(Eth - dE, 0.0) / ti.max(Eth, 1e-30) * A0 / A1
            if T > rhs: hi = lt
            else: lo = lt
        return ti.exp(0.5 * (lo + hi))

    @ti.func
    def chem_relax(self, f2, fi, nH, ntot, T, dt, f2e, fie):
        """relax (f2,fi) toward equilibrium at T over time dt.  The rates are the
        quadratic reaction rates linearised between the current and equilibrium
        states, so they are right both near and far from equilibrium."""
        # H2 + M <-> 2H + M : linearised rate n_M k_r (K_d + 4 n_HI,eq); k_d = k_r K_d
        lnkr = self.tab_at(3, T); lnKd = self.tab_at(1, T)
        nHI = ti.max(0.5 * ((1.0 - f2e - fie) + (1.0 - f2 - fi)), 1e-30) * nH
        rd = ti.exp(ti.min(lnkr + ti.log(ntot) + ti.log(dt) + self.logaddexp(lnKd, ti.log(2.0 * nHI)), 30.0))
        # e + H <-> p + 2e : rate n_e k_i (1 + 2 n_e / K_i); three-body k_3 = k_i / K_i
        lnki = self.tab_at(4, T); lnKi = self.tab_at(2, T)
        ne = (0.5 * (fi + fie) + 1e-12) * nH
        ri = ti.exp(ti.min(lnki + ti.log(ne) + ti.log(dt) + self.logaddexp(0.0, ti.log(2.0 * ne) - lnKi), 30.0))
        # radiative recombination balanced by photoionisation at T_rad = T (local
        # thermodynamic equilibrium with the radiation; the runner replaces this
        # with the radiation mesh temperature in transparent gas)
        ri += ti.min(2.0 * ne * 2.59e-13 * ti.pow(T / 1e4, -0.7) * dt, 1e30)
        f2n = f2e + (f2 - f2e) * ti.exp(-ti.min(rd, 50.0))
        fin = fie + (fi - fie) * ti.exp(-ti.min(ri, 50.0))
        if f2n + fin > 1.0:
            s = f2n + fin; f2n /= s; fin /= s
        return f2n, fin

    # --------------------------------------------------------------- collisions
    @ti.kernel
    def collide_pairs(self, dt0: ti.f32, mixed: ti.i32, rho_box: ti.f32):
        """Collide the pairs in (pa, pb).  If mixed==1 the box is well mixed with
        density rho_box; otherwise each pair shares a cell and uses the local
        density rho_p.  mixed==2: like 0, with the time step of the pair's
        statistics level, dt_lev[lev_stat] (pairs on levels not due are skipped)."""
        for k in range(self.npair[None]):
            i = self.pa[k]; j = self.pb[k]
            ok = 1
            dt = dt0
            if mixed == 2:
                dt = self.dt_lev[self.lev_stat[i]]
                if dt <= 0:
                    ok = 0
            rho = rho_box
            if mixed != 1:
                rho = 0.5 * (self.rho_p[i] + self.rho_p[j])
            if self.m[i] <= 0 or self.m[j] <= 0:
                ok = 0
            if self.kp[i] > 0.5 or self.kp[j] > 0.5:      # kinetic-pressure particles: kp_collide
                ok = 0
            if ok == 1 and rho > 0:
                # Unequal masses (after particle splitting): only the overlapping mass
                # mc = min(mi, mj) collides, as an equal-mass pair; the heavier particle's
                # collided part is then merged back with its uncollided rest.  An unequal
                # pair collision would instead drive the pair to equal energy per
                # particle, i.e. light particles hotter per gram than heavy ones.
                mi = self.m[i]; mj = self.m[j]
                mc = ti.min(mi, mj)
                wi = 0.5; wj = 0.5
                vi_old = self.v[i]; vj_old = self.v[j]
                ei_old = self.e[i]; ej_old = self.e[j]
                E0p = ti.cast(0.0, ti.f64)
                if ti.static(self.exact_rounding):
                    E0p = self.pair_energy64(i, j)
                f2i_old = self.f2[i]; fii_old = self.fi[i]; f2j_old = self.f2[j]; fij_old = self.fi[j]
                ui = self.npg(self.f2[i], self.fi[i]); uj = self.npg(self.f2[j], self.fi[j])   # 1/mu
                vi = self.v[i]; vj = self.v[j]
                V = wi * vi + wj * vj
                g = vi - vj
                Erel = 0.5 * wi * wj * g.dot(g)               # per gram of pair, (km/s)^2
                Eint = wi * self.e[i] + wj * self.e[j]
                # mean-energy coefficients: Erel_mean = A_tr kT/m_H, Eint_mean = (Ai+Aj) kT/m_H
                A_tr = 1.5 * wi * wj * (ui + uj)
                # collision temperature, iterated because zeta depends on T
                Tc = (Erel + Eint) / (self.kmH * (A_tr + 1e-6))
                zi = 0.0; zj = 0.0
                # internal degrees of freedom from the smoothed local temperature
                # (using the noisy pair temperature biases variable-DOF Larsen-Borgnakke)
                Tl = 0.5 * (self.T_p[i] + self.T_p[j])
                zi = self.zeta(Tl, self.f2[i], self.fi[i]); zj = self.zeta(Tl, self.f2[j], self.fi[j])
                Tc = (Erel + Eint) / (self.kmH * (A_tr + 0.5 * wi * zi * ui + 0.5 * wj * zj * uj))
                # number of collisions this step (Maxwell molecules: rate n sigma <g>)
                ntot = rho / m_H * 0.5 * (ui + uj)
                gmean = ti.sqrt(8.0 * self.kmH * Tc * 0.5 * (ui + uj) * 2.0 / 3.14159265) * 1e5   # cm/s
                P = ntot * self.sigma * gmean * dt
                dtc = dt                                # time step seen by the chemistry
                if mixed != 1 and self.coll_f[None] > 0:
                    # In the dense gas the true mean free path is far below the partner
                    # separation d (up to a collision-cell size), so a full collision
                    # every step lets heat hop a distance d per step: a numerical heat
                    # conduction ~ d^2/dt that keeps a compressing core isothermal.
                    # Capping the rate at coll_f <g>/d makes the effective mean free
                    # path ~ d and the conduction ~ <g> d, the least a particle gas allows.
                    sep = (self.x[i] - self.x[j]).norm() * AU
                    Pc = self.coll_f[None] * gmean * dt / ti.max(sep, 1.0)
                    if Pc < P:
                        dtc = dt * ti.min(P, 1.0) / ti.max(ti.min(Pc, 1.0), 1e-6)
                        P = Pc
                nc = ti.cast(ti.floor(P), ti.i32)
                if ti.random(ti.f32) < P - ti.floor(P):
                    nc += 1
                nc = ti.min(nc, NMAX_COLL)
                if P > 4.0:
                    nc = NMAX_COLL
                for c in range(nc):
                    Ai = 0.5 * wi * zi * ui; Aj = 0.5 * wj * zj * uj
                    if ti.random(ti.f32) * self.z_rot < 1.0 and Ai + Aj > 1e-6:
                        Ec = Erel + Eint
                        # Larsen-Borgnakke: share in proportion to mean-energy coefficients
                        fint = self.beta_rv(Ai + Aj, A_tr)
                        Eint = Ec * fint; Erel = Ec - Eint
                        si = 0.0
                        if Ai > 0 and Aj > 0:
                            si = self.beta_rv(Ai, Aj)
                        elif Ai > 0:
                            si = 1.0
                        self.e[i] = Eint * si / wi
                        self.e[j] = Eint * (1 - si) / wj
                    gp = ti.sqrt(2.0 * ti.max(Erel, 0.0) / (wi * wj)) * self.iso()
                    vi = V + wj * gp; vj = V - wi * gp
                # chemistry: relax toward detailed-balance equilibrium at the local temperature (pair-temperature
                # noise would bias the steeply T-dependent equilibrium)
                # chemistry only where something can react: warm gas, or gas not in the
                # cold state (fully molecular, neutral).  Below ~700 K the equilibrium
                # is "all H2, no ions", so the expensive solve is skipped.
                cold = Tl < 700.0 and self.f2[i] > 0.99999 and self.f2[j] > 0.99999 and \
                    self.fi[i] < 1e-10 and self.fi[j] < 1e-10
                if self.chem_on == 1 and nc > 0 and not cold:
                    nH = rho * self.X / m_H
                    chem0 = wi * (self.eD * (1 - self.f2[i] - self.fi[i]) + (self.eD + self.eI) * self.fi[i]) + \
                        wj * (self.eD * (1 - self.f2[j] - self.fi[j]) + (self.eD + self.eI) * self.fi[j])
                    gq = vi - vj
                    Eth0 = 0.5 * wi * wj * gq.dot(gq) + wi * self.e[i] + wj * self.e[j]
                    # thermal energy of the pair measured against the smoothed local T (removes pair noise)
                    ui0 = self.npg(self.f2[i], self.fi[i]); uj0 = self.npg(self.f2[j], self.fi[j])
                    EthL = self.kmH * Tl * (1.5 * wi * wj * (ui0 + uj0) + 0.5 * wi * zi * ui0 + 0.5 * wj * zj * uj0)
                    Ts = self.energy_consistent_T(self.f2[i], self.fi[i], self.f2[j], self.fi[j], wi, wj, nH, Tl, EthL)
                    f2e, fie = self.equilibrium(nH, Ts)
                    f2i, fii = self.chem_relax(self.f2[i], self.fi[i], nH, ntot, Ts, dtc, f2e, fie)
                    f2j, fij = self.chem_relax(self.f2[j], self.fi[j], nH, ntot, Ts, dtc, f2e, fie)
                    chem1 = wi * (self.eD * (1 - f2i - fii) + (self.eD + self.eI) * fii) + \
                        wj * (self.eD * (1 - f2j - fij) + (self.eD + self.eI) * fij)
                    dE = chem1 - chem0                 # energy stored in (or released from) chemistry
                    gg = vi - vj
                    Er = 0.5 * wi * wj * gg.dot(gg)
                    Eth = Er + wi * self.e[i] + wj * self.e[j]
                    lam = 1.0
                    if dE > 0.5 * Eth:                 # limit an endothermic step to half the thermal pool
                        lam = 0.5 * Eth / dE
                    dE *= lam
                    f2i = self.f2[i] + lam * (f2i - self.f2[i]); fii = self.fi[i] + lam * (fii - self.fi[i])
                    f2j = self.f2[j] + lam * (f2j - self.f2[j]); fij = self.fi[j] + lam * (fij - self.fi[j])
                    # destroyed molecules hand their rotational/vibrational energy to translation
                    ei_new = self.e[i]; ej_new = self.e[j]
                    if f2i < self.f2[i]:
                        ei_new = self.e[i] * f2i / ti.max(self.f2[i], 1e-12)
                    if f2j < self.f2[j]:
                        ej_new = self.e[j] * f2j / ti.max(self.f2[j], 1e-12)
                    Erel_new = Er + wi * (self.e[i] - ei_new) + wj * (self.e[j] - ej_new)
                    # remove dE from the thermal pool, keeping its translation/internal split
                    s2 = ti.max((Eth - dE) / ti.max(Eth, 1e-30), 0.0)
                    sv = ti.sqrt(s2 * Erel_new / ti.max(Er, 1e-30))
                    Vc = wi * vi + wj * vj
                    vi = Vc + (vi - Vc) * sv; vj = Vc + (vj - Vc) * sv
                    self.e[i] = ei_new * s2; self.e[j] = ej_new * s2
                    self.f2[i] = f2i; self.fi[i] = fii; self.f2[j] = f2j; self.fi[j] = fij
                self.v[i] = vi; self.v[j] = vj
                if mi != mj:
                    dE = self.merge_rest(i, mc, mi, vi_old, ei_old, f2i_old, fii_old) + \
                        self.merge_rest(j, mc, mj, vj_old, ej_old, f2j_old, fij_old)
                    # the kinetic energy lost by the averaging goes back into the pair's
                    # relative motion (momentum unchanged); internal energy is no place for
                    # it, since rotation is frozen in cold H2 and would never give it back
                    vi = self.v[i]; vj = self.v[j]
                    Vc = (mi * vi + mj * vj) / (mi + mj)
                    Erl = 0.5 * (mi * (vi - Vc).dot(vi - Vc) + mj * (vj - Vc).dot(vj - Vc))
                    if Erl > 1e-6 * dE and Erl > 0:
                        sc = ti.sqrt(1.0 + dE / Erl)
                        self.v[i] = Vc + (vi - Vc) * sc; self.v[j] = Vc + (vj - Vc) * sc
                    else:
                        self.e[i] += dE / (mi + mj); self.e[j] += dE / (mi + mj)
                if ti.static(self.exact_rounding):
                    self.pair_energy_guard(i, j, E0p)

    # ------------------------------------ angular momentum of the collisions (14 Dec)
    def enable_coll_angmom(self):
        self.vc0 = ti.Vector.field(3, ti.f32, self.n_max)

    @ti.kernel
    def save_v(self):
        for p in range(self.n[None]):
            self.vc0[p] = self.v[p]

    @ti.func
    def _v64(self, a):
        return ti.Vector([ti.cast(a[k], ti.f64) for k in ti.static(range(3))])

    @ti.kernel
    def restore_cell_L(self):
        """--coll-angmom on: a pair collision sends two particles a distance apart off in a
        random direction, which keeps momentum and energy but erases the pair's own spin
        mu d x g.  After the collisions each cell's velocities about its centre of mass are
        split into the rigid rotation that carries their angular momentum and a rest u' that
        carries none (the cross terms of the energy vanish); the rotation is set back to the
        one of before the collisions, omega = I^-1 L_before.  The energy then left,
        K + E_int - E_rot, goes to u' and the internal energy: the change of E_rot is shared by degrees
        of freedom, or (2-3 particles, or if one would go negative) in the proportion the
        collisions left them in, so the balance of the degrees of freedom nearly holds in cells
        with few particles too (tools/t_collam.py B: e_int ~1% low at 5, ~7% at 2.5 per cell).  Never
        negative (except after endothermic chemistry: then the cell is left as it is).
        One thread per cell; double precision, but no atomics."""
        for s in range(self.n[None]):
            p0 = self.sorted[s]; c = self.cell[p0]
            first = 0
            if c >= 0:
                # entries beyond the sorted total are stale: they never sit at a cell's start
                if self.starts[c] == s and self.counts[c] >= 2:
                    first = 1
            if first == 1:
                cnt = self.counts[c]
                z3 = ti.Vector([0.0, 0.0, 0.0], ti.f64)
                M = ti.cast(0.0, ti.f64); r2 = ti.cast(0.0, ti.f64); nd = 0; ch = 0
                x0 = self._v64(self.x[p0]); v0 = self._v64(self.vc0[p0])
                xc = z3; vo = z3; vn = z3
                for a in range(cnt):
                    p = self.sorted[s + a]
                    if self.kp[p] < 0.5:
                        m = ti.cast(self.m[p], ti.f64); M += m; nd += 1
                        q = self._v64(self.x[p]) - x0
                        xc += m * q; r2 += m * q.dot(q)
                        vo += m * (self._v64(self.vc0[p]) - v0); vn += m * (self._v64(self.v[p]) - v0)
                        dv = self.v[p] - self.vc0[p]
                        if dv.dot(dv) > 0:
                            ch = 1
                if ch == 1 and nd >= 2:
                    xc /= M; vo /= M; vn /= M; r2 = r2 / M - xc.dot(xc)
                    if r2 > 0:
                        rs = ti.sqrt(r2)              # positions / rs, masses / M
                        L0 = z3; L1 = z3
                        K1 = ti.cast(0.0, ti.f64); Ei = ti.cast(0.0, ti.f64)
                        I = ti.Matrix.zero(ti.f64, 3, 3)
                        for a in range(cnt):
                            p = self.sorted[s + a]
                            if self.kp[p] < 0.5:
                                f = ti.cast(self.m[p], ti.f64) / M; q = (self._v64(self.x[p]) - x0 - xc) / rs
                                un = self._v64(self.v[p]) - v0 - vn; uo = self._v64(self.vc0[p]) - v0 - vo
                                L0 += f * q.cross(uo); L1 += f * q.cross(un)
                                K1 += 0.5 * f * un.dot(un); Ei += f * ti.cast(self.e[p], ti.f64)
                                I += f * (q.dot(q) * ti.Matrix.identity(ti.f64, 3) - q.outer_product(q))
                        # trace(I) = 2; the small term handles particles on a line (no inertia about it)
                        Iv = (I + 1e-9 * ti.Matrix.identity(ti.f64, 3)).inverse()
                        w0 = Iv @ L0; w1 = Iv @ L1
                        Kr = ti.cast(0.0, ti.f64); Er = ti.cast(0.0, ti.f64)
                        for a in range(cnt):
                            p = self.sorted[s + a]
                            if self.kp[p] < 0.5:
                                f = ti.cast(self.m[p], ti.f64) / M; q = (self._v64(self.x[p]) - x0 - xc) / rs
                                ur = self._v64(self.v[p]) - v0 - vn - w1.cross(q); ut = w0.cross(q)
                                Kr += 0.5 * f * ur.dot(ur); Er += 0.5 * f * ut.dot(ut)
                        A = K1 + Ei - Er; B = Kr + Ei     # energy for u' and internal, and what they hold now
                        if A >= 0 and B > 1e-9 * (K1 + Ei):
                            s2 = A / B; sk = s2
                            # by degrees of freedom where both stay positive (less bias from 4 particles on, t_collam B)
                            zt = self.zeta(self.T_p[p0], self.f2[p0], self.fi[p0])
                            at = 3.0 / (3.0 + zt); d = A - B
                            if nd >= 4 and Kr + at * d > 0 and Ei + (1.0 - at) * d > 0 and Ei > 0:
                                sk = 1.0 + at * d / Kr; s2 = 1.0 + (1.0 - at) * d / Ei
                            sc = ti.sqrt(sk)
                            for a in range(cnt):
                                p = self.sorted[s + a]
                                if self.kp[p] < 0.5:
                                    q = (self._v64(self.x[p]) - x0 - xc) / rs
                                    ur = self._v64(self.v[p]) - v0 - vn - w1.cross(q)
                                    un = v0 + vo + w0.cross(q) + sc * ur
                                    self.v[p] = ti.Vector([ti.cast(un[k], ti.f32) for k in ti.static(range(3))])
                                    self.e[p] = ti.cast(ti.cast(self.e[p], ti.f64) * s2, ti.f32)

    @ti.func
    def pair_energy64(self, i, j):
        """kinetic + internal + chemical energy of particles i, j in f64 [M_sun (km/s)^2]"""
        s = ti.cast(0.0, ti.f64)
        for q in ti.static(range(2)):
            p = i if q == 0 else j
            m = ti.cast(self.m[p], ti.f64); v = self.v[p]
            f2 = ti.cast(self.f2[p], ti.f64); fi = ti.cast(self.fi[p], ti.f64)
            vx = ti.cast(v[0], ti.f64); vy = ti.cast(v[1], ti.f64); vz = ti.cast(v[2], ti.f64)
            s += m * (0.5 * (vx * vx + vy * vy + vz * vz) + ti.cast(self.e[p], ti.f64)
                      + ti.cast(self.eD, ti.f64) * (1.0 - f2 - fi) + ti.cast(self.eD + self.eI, ti.f64) * fi)
        return s

    @ti.func
    def pair_energy_guard(self, i, j, E0):
        """--exact-rounding: a pair collision conserves the pair's energy exactly by design;
        what f32 rounding (fast division, square roots) lost or gained is returned to the
        pair's relative motion in f64 (momentum unchanged) and summed in coll_fix"""
        d = E0 - self.pair_energy64(i, j)
        if d != 0:
            mi = ti.cast(self.m[i], ti.f64); mj = ti.cast(self.m[j], ti.f64)
            vi = ti.Vector([ti.cast(self.v[i][k], ti.f64) for k in ti.static(range(3))])
            vj = ti.Vector([ti.cast(self.v[j][k], ti.f64) for k in ti.static(range(3))])
            Vc = (mi * vi + mj * vj) / (mi + mj)
            Erl = 0.5 * (mi * (vi - Vc).dot(vi - Vc) + mj * (vj - Vc).dot(vj - Vc))
            if Erl > 0 and Erl + d > 0:
                sc = ti.sqrt(1.0 + d / Erl)
                vi = Vc + (vi - Vc) * sc; vj = Vc + (vj - Vc) * sc
                self.v[i] = ti.Vector([ti.cast(vi[k], ti.f32) for k in ti.static(range(3))])
                self.v[j] = ti.Vector([ti.cast(vj[k], ti.f32) for k in ti.static(range(3))])
                ti.atomic_add(self.coll_fix[0], d); ti.atomic_add(self.coll_fix[1], ti.abs(d))

    @ti.func
    def merge_rest(self, p, mc, mp, v_old, e_old, f2_old, fi_old):
        """Mix the collided part (mass mc, current values) of particle p with its
        uncollided rest (mass mp - mc, old values).  Momentum, composition, internal
        and chemical energy are conserved by the mass-weighted mean; returns the
        kinetic energy lost by averaging the two velocities [mass x (km/s)^2]."""
        lost = 0.0
        if mp > mc:
            a = mc / mp; b = 1.0 - a
            dv = self.v[p] - v_old
            self.v[p] = a * self.v[p] + b * v_old
            self.e[p] = a * self.e[p] + b * e_old
            self.f2[p] = a * self.f2[p] + b * f2_old
            self.fi[p] = a * self.fi[p] + b * fi_old
            lost = 0.5 * mp * a * b * dv.dot(dv)
        return lost

    @ti.kernel
    def set_T_uniform(self, T: ti.f32):
        for i in range(self.n[None]):
            self.T_p[i] = T

    # ------------------------------------------------------------- pairing
    def alloc_cells(self, ncells):
        """Allocate the cell-count arrays once, before any pairing kernel runs
        (Taichi kernels keep references to the fields they were compiled with)."""
        self._ensure_cells(ncells)

    def _ensure_cells(self, ncells):
        if ncells > self.ncell_cap:
            if self.ncell_cap > 0:
                raise RuntimeError(f"collision-cell arrays sized for {self.ncell_cap} cells, {ncells} needed; "
                                   "call alloc_cells() with the maximum before the run")
            cap = max(ncells, 1)
            self.counts = ti.field(ti.i32, cap)
            self.starts = ti.field(ti.i32, cap)
            self.cursor = ti.field(ti.i32, cap)
            self.ncell_cap = cap
            self.blocksum = ti.field(ti.i32, cap // SCAN_B + 2)

    @ti.kernel
    def _count(self, ncells: ti.i32):
        for c in range(ncells):
            self.counts[c] = 0; self.cursor[c] = 0
        for p in range(self.n[None]):
            c = self.cell[p]
            if c >= 0:
                ti.atomic_add(self.counts[c], 1)

    @ti.kernel
    def _scan_blocks(self, ncells: ti.i32):
        """inclusive prefix sum of counts into starts, in three passes over
        blocks of SCAN_B cells (works the same on every backend)"""
        nb = (ncells + SCAN_B - 1) // SCAN_B
        for b in range(nb):                          # 1: sum of each block
            acc = 0
            for k in range(SCAN_B):
                c = b * SCAN_B + k
                if c < ncells:
                    acc += self.counts[c]
            self.blocksum[b] = acc
        ti.loop_config(serialize=True)
        for b in range(1):                           # 2: exclusive scan of the block sums
            run = 0
            for q in range(nb):
                v = self.blocksum[q]
                self.blocksum[q] = run
                run += v
        for b in range(nb):                          # 3: scan inside each block
            acc = self.blocksum[b]
            for k in range(SCAN_B):
                c = b * SCAN_B + k
                if c < ncells:
                    acc += self.counts[c]
                    self.starts[c] = acc

    # --cell-scan tiled (opt-in, 8 Dec): the same inclusive prefix sum of counts into starts
    # (integers, so bit for bit the same), with memory access a GPU can combine.  _scan_blocks
    # gives each thread SCAN_B = 512 consecutive cells, so neighbouring threads read 2 KB apart
    # (60-88 ms per substep on the GTX 1050 at 20-29M cells, NEXT_STEPS "Profile with the
    # recommended flags").  Here each thread owns a tile of SCAN_T = 4 cells (neighbouring
    # threads, neighbouring tiles), tile sums go up a tree of levels (each 4x shorter, kept in
    # scan_aux) until <= SCAN_TOP remain, one thread scans that, and the exclusive offsets come
    # back down.  Integer adds only, no atomics.
    def _scan_levels(self, ncells):
        """offsets and lengths of the tile-sum levels in scan_aux for ncells cells"""
        lv = []
        n, off = ncells, 0
        while True:
            n = (n + SCAN_T - 1) // SCAN_T
            lv.append((off, n))
            off += n
            if n <= SCAN_TOP:
                return lv, off

    def _ensure_scan_aux(self):
        if self.scan_aux is None:
            _, size = self._scan_levels(max(self.ncell_cap, 1))
            self.scan_aux = ti.field(ti.i32, size + 1)

    @ti.kernel
    def _tile_up0(self, n0: ti.i32):
        n1 = (n0 + SCAN_T - 1) // SCAN_T
        for t in range(n1):
            acc = 0
            for j in range(SCAN_T):
                c = t * SCAN_T + j
                if c < n0:
                    acc += self.counts[c]
            self.scan_aux[t] = acc

    @ti.kernel
    def _tile_up(self, oi: ti.i32, n: ti.i32, oo: ti.i32):
        m = (n + SCAN_T - 1) // SCAN_T
        for t in range(m):
            acc = 0
            for j in range(SCAN_T):
                c = t * SCAN_T + j
                if c < n:
                    acc += self.scan_aux[oi + c]
            self.scan_aux[oo + t] = acc

    @ti.kernel
    def _tile_top(self, o: ti.i32, n: ti.i32):
        ti.loop_config(serialize=True)
        for b in range(1):                       # exclusive scan of the top level, one thread
            run = 0
            for c in range(n):
                v = self.scan_aux[o + c]
                self.scan_aux[o + c] = run
                run += v

    @ti.kernel
    def _tile_down(self, oi: ti.i32, n: ti.i32, op: ti.i32):
        """level at oi (n tile sums) -> exclusive prefixes, from the parent's (at op)"""
        m = (n + SCAN_T - 1) // SCAN_T
        for t in range(m):
            acc = self.scan_aux[op + t]
            for j in range(SCAN_T):
                c = t * SCAN_T + j
                if c < n:
                    v = self.scan_aux[oi + c]
                    self.scan_aux[oi + c] = acc
                    acc += v

    @ti.kernel
    def _tile_down0(self, n0: ti.i32):
        """inclusive prefix sums of counts into starts (as _scan_blocks)"""
        n1 = (n0 + SCAN_T - 1) // SCAN_T
        for t in range(n1):
            acc = self.scan_aux[t]
            for j in range(SCAN_T):
                c = t * SCAN_T + j
                if c < n0:
                    acc += self.counts[c]
                    self.starts[c] = acc

    def _scan_tiled(self, ncells):
        self._ensure_scan_aux()
        lv, _ = self._scan_levels(ncells)
        self._tile_up0(ncells)
        for k in range(1, len(lv)):
            self._tile_up(lv[k - 1][0], lv[k - 1][1], lv[k][0])
        self._tile_top(lv[-1][0], lv[-1][1])
        for k in range(len(lv) - 2, -1, -1):
            self._tile_down(lv[k][0], lv[k][1], lv[k + 1][0])
        self._tile_down0(ncells)

    def scan_cells(self, ncells):
        """inclusive prefix sum counts -> starts, by the method chosen with --cell-scan"""
        if self.cell_scan == "tiled":
            self._scan_tiled(ncells)
        else:
            self._scan_blocks(ncells)

    @ti.kernel
    def _scatter(self, ncells: ti.i32):
        for c in range(ncells):                       # inclusive -> exclusive
            self.starts[c] -= self.counts[c]
        for p in range(self.n[None]):
            c = self.cell[p]
            if c >= 0:
                self.sorted[self.starts[c] + ti.atomic_add(self.cursor[c], 1)] = p

    @ti.func
    def _modinv(self, a, m):
        # extended Euclid; a and m are coprime
        t = ti.cast(0, ti.i64); nt = ti.cast(1, ti.i64)
        r = ti.cast(m, ti.i64); nr = ti.cast(a, ti.i64)
        while nr != 0:
            q = r // nr
            t, nt = nt, t - q * nt
            r, nr = nr, r - q * nr
        if t < 0:
            t += m
        return t

    @ti.kernel
    def _make_pairs(self, total: ti.i32, a: ti.i64, seed: ti.i32):
        """Inside each cell, order its particles by a random affine permutation
        k -> (a k + b) mod count (a is a large prime, so it is a permutation) and
        pair neighbours in that order.  New a and b every step."""
        self.npair[None] = 0
        for s in range(total):
            p = self.sorted[s]; c = self.cell[p]
            cnt = ti.cast(self.counts[c], ti.i64)
            if ti.static(self.pair_fix):
                # particles that sit out this sub-step (cell -1) are not sorted: beyond the sorted
                # total, sorted[] holds entries of earlier sub-steps, which made extra pairs
                if c < 0 or s >= self.starts[c] + self.counts[c]:
                    cnt = 0
            if cnt >= 2:
                k = ti.cast(s - self.starts[c], ti.i64)
                h = ti.cast((c * 1103515245 + seed * 12345) & 0x7fffffff, ti.i64)
                b = h % cnt
                am = a % cnt
                t = (am * k + b) % cnt
                if t % 2 == 0 and t + 1 < cnt:
                    inv = self._modinv(am, cnt)
                    k2 = (inv * ((t + 1 - b + cnt) % cnt)) % cnt
                    q = self.sorted[self.starts[c] + ti.cast(k2, ti.i32)]
                    idx = ti.atomic_add(self.npair[None], 1)
                    self.pa[idx] = p; self.pb[idx] = q

    @ti.kernel
    def _make_pairs_nn(self, ncells: ti.i32, a: ti.i64, seed: ti.i32):
        """Near-neighbour pairing: each cell's particles are put in Morton order of
        their position inside the cell (insertion sort, cells up to NN_MAX particles)
        and neighbours in that order are paired, starting at a random offset.  Larger
        cells fall back to the random pairing."""
        self.npair[None] = 0
        for c in range(ncells):
            cnt = self.counts[c]
            if cnt >= 2:
                st = self.starts[c]
                h = (c * 1103515245 + seed * 12345) & 0x7fffffff
                if cnt <= NN_MAX:
                    for u in range(1, cnt):
                        pu = self.sorted[st + u]; ku = self.subk[pu]
                        w = u - 1
                        while w >= 0 and self.subk[self.sorted[st + w]] > ku:
                            self.sorted[st + w + 1] = self.sorted[st + w]
                            w -= 1
                        self.sorted[st + w + 1] = pu
                    k = (h >> 7) & 1
                    while k + 1 < cnt:
                        idx = ti.atomic_add(self.npair[None], 1)
                        self.pa[idx] = self.sorted[st + k]; self.pb[idx] = self.sorted[st + k + 1]
                        k += 2
                else:
                    cn = ti.cast(cnt, ti.i64)
                    b = ti.cast(h, ti.i64) % cn
                    am = a % cn
                    inv = self._modinv(am, cn)
                    for k in range(cnt):
                        t = (am * k + b) % cn
                        if t % 2 == 0 and t + 1 < cn:
                            k2 = (inv * ((t + 1 - b + cn) % cn)) % cn
                            idx = ti.atomic_add(self.npair[None], 1)
                            self.pa[idx] = self.sorted[st + k]
                            self.pb[idx] = self.sorted[st + ti.cast(k2, ti.i32)]

    _PRIMES = (1000000007, 1000000009, 1000000021, 1000000033, 1000000087, 1000000093, 1000000097,
               1000000103, 1000000123, 1000000181, 998244353, 2147483647)   # primes > any cell count

    def pair_by_cell(self, ncells, nn=None):
        """Pair particles that share a collision cell (cell[] set beforehand); with
        nn (default: self.nn_pair) near neighbours inside the cell (subk set too)."""
        self._ensure_cells(ncells)
        self._count(ncells)
        self.scan_cells(ncells)
        self._scatter(ncells)
        self._step_seed += 1
        rng = np.random.default_rng(self._step_seed)
        a = int(rng.choice(self._PRIMES))
        if self.nn_pair if nn is None else nn:
            self._make_pairs_nn(ncells, a, int(rng.integers(1, 2**30)))
        else:
            self._make_pairs(self.n[None], a, int(rng.integers(1, 2**30)))

    @ti.kernel
    def _all_cell0(self):
        for p in range(self.n[None]):
            self.cell[p] = 0 if self.m[p] > 0 else -1

    @ti.kernel
    def random_keys(self):
        for i in range(self.n[None]):
            self.key[i] = ti.cast(ti.random(ti.f32) * 1e9, ti.i64)
            self.perm[i] = i

    def pair_mixed(self):
        """Well-mixed box: random pairs over all particles; local T = box T."""
        self.set_T_uniform(float(self.box_T()))
        self._all_cell0()
        self.pair_by_cell(1, nn=False)

    # ---------------------------------------------------------------- utilities
    @ti.kernel
    def scale_velocities(self, s: ti.f32):
        """Homologous compression: peculiar velocities scale with the box."""
        for i in range(self.n[None]):
            self.v[i] *= s

    def init_uniform(self, n, T, f2, fi, e_frac=0.0, mass=1.0, seed=0):
        """Maxwellian at temperature T with given composition; e_frac sets the
        internal energy as a fraction of its equilibrium value at T."""
        rng = np.random.default_rng(seed)
        self.n[None] = n
        imu = self.X * (0.5 * f2 + (1 - f2 - fi) + 2 * fi) + self.Y / 4
        sig = np.sqrt(self.kmH * T * imu)
        v = rng.normal(0, sig, (n, 3)).astype(np.float32)
        v -= v.mean(0)
        pad = lambda a: np.concatenate([a, np.zeros((self.n_max - n,) + a.shape[1:], a.dtype)])
        self.v.from_numpy(pad(v))
        self.x.from_numpy(pad(rng.random((n, 3)).astype(np.float32)))
        eint = e_frac * mp.internal_energy(np.array([T]), f2, self.X, self.ortho_para)[0] / KMS2
        self.e.from_numpy(pad(np.full(n, eint, np.float32)))
        self.f2.from_numpy(pad(np.full(n, f2, np.float32)))
        self.fi.from_numpy(pad(np.full(n, fi, np.float32)))
        self.m.from_numpy(pad(np.full(n, mass, np.float32)))

    @ti.kernel
    def _sums(self) -> ti.types.vector(8, ti.f32):
        s = ti.Vector([0.0] * 8)
        for i in range(self.n[None]):
            w = self.m[i]
            s += ti.Vector([w, w * self.v[i][0], w * self.v[i][1], w * self.v[i][2],
                            w * self.v[i].dot(self.v[i]), w * self.f2[i], w * self.fi[i], 0.0])
        return s

    def box_T(self):
        s = self._sums().to_numpy().astype(np.float64)
        M = s[0]; vc = s[1:4] / M
        sig2 = (s[4] / M - vc.dot(vc)) / 3.0
        F2 = s[5] / M; FI = s[6] / M
        imu = self.X * (0.5 * F2 + (1 - F2 - FI) + 2 * FI) + self.Y / 4
        return max(sig2 / (self.kmH * imu), 2.0)

    @ti.func
    def needs_split(self, p, n_jeans, m_min):
        """the local Jeans mass holds fewer than n_jeans particles of this mass
        (with hysteresis 2, so both halves still satisfy M_J / n_jeans)"""
        out = 0
        rho = self.rho_p[p]
        if self.m[p] > 0 and rho > 0 and 0.5 * self.m[p] >= m_min:
            T = ti.max(self.T_p[p], 2.7)
            cs_g = ti.sqrt(k_B * T / (2.33 * m_H) / G)                    # c_s / sqrt(G)
            MJ = 2.9156 * (cs_g * cs_g * cs_g / M_sun) / ti.sqrt(rho)     # pi^2.5/6 c_s^3/(G^1.5 rho^0.5) [M_sun]
            if self.m[p] > 2.0 * MJ / n_jeans:
                out = 1
            # the kinetic-pressure mode needs its pressure profile resolved by particles
            if self.kp_msplit[None] > 0 and rho > ti.max(self.kp_par[0], self.kp_rsplit[None]) \
                    and self.m[p] > 2.0 * self.kp_msplit[None]:
                out = 1
        return out

    @ti.func
    def halve_into(self, p, q, v_new, rho):
        """make q a copy of p with half its mass and velocity v_new; p keeps its
        velocity and the other half.  The halves are placed +-0.35 particle spacings
        from the parent's position (centre of mass unchanged), so a split parent's mass
        stays spread over the volume it represented instead of piling into one point."""
        half = 0.5 * self.m[p]
        h = ti.pow(self.m[p] / (rho * (AU ** 3 / M_sun)), 1.0 / 3.0)      # particle spacing [AU]
        d = 0.35 * h * self.iso()
        x = self.x[p]
        self.m[p] = half; self.m[q] = half
        self.x[p] = x + d; self.x[q] = x - d
        self.xr[q] = self.xr[p]                    # (--compensated-drift residual, sub-ulp)
        self.v[q] = v_new; self.e[q] = self.e[p]
        self.f2[q] = self.f2[p]; self.fi[q] = self.fi[p]
        self.rad[p] *= 0.5; self.rad[q] = self.rad[p]
        self.lev_leaf[q] = self.lev_leaf[p]; self.lev_stat[q] = self.lev_stat[p]
        self.T_p[q] = self.T_p[p]; self.rho_p[q] = rho
        self.dEr[q] = 0.0; self.dEq[q] = 0.0; self.cell[q] = -1
        self.rung[q] = self.rung[p]     # same place in the kick cycle as its other half
        self.w[q] = self.w[p]; self.kp[q] = self.kp[p]
        self.akp[q] = self.akp[p]; self.gkp[q] = self.gkp[p]; self.ubar[q] = self.ubar[p]
        self.ekp[q] = self.ekp[p]; self.kp_ok[q] = self.kp_ok[p]; self.rho_k[q] = self.rho_k[p]; self.vkp[q] = self.vkp[p]

    @ti.kernel
    def split(self, n_jeans: ti.f32, m_min: ti.f32, n_cap: ti.i32) -> ti.i32:
        """Particle splitting where the local Jeans mass holds fewer than n_jeans
        particles, done on the collision pairs of this step: a pair (A, B) of
        neighbours becomes four half-mass particles.  A1, B1 keep the old
        velocities; A2, B2 take the velocities of an elastic A-B collision with a
        random scattering direction.  Mass, momentum and energy are conserved
        exactly, and the halves of each parent separate at the thermal speed (a
        particle split into two identical copies would stay a clump of copies).
        Needs the pair list (pa, pb) of the current particle order."""
        made = 0
        for k in range(self.npair[None]):
            i = self.pa[k]; j = self.pb[k]
            if self.needs_split(i, n_jeans, m_min) == 1 and self.needs_split(j, n_jeans, m_min) == 1:
                q = ti.atomic_add(self.n[None], 2)
                if q + 1 < n_cap:
                    mi = self.m[i]; mj = self.m[j]; M = mi + mj
                    wi = mi / M; wj = mj / M
                    vi = self.v[i]; vj = self.v[j]
                    V = wi * vi + wj * vj
                    gp = (vi - vj).norm() * self.iso()
                    self.halve_into(i, q, V + wj * gp, self.rho_p[i])
                    self.halve_into(j, q + 1, V - wi * gp, self.rho_p[j])
                    made += 2
        return made

    # ------------------------------------------------- kinetic-pressure mode
    @ti.kernel
    def kp_switch(self):
        """Particles whose statistics-cell density passes rho_on become kinetic-pressure
        particles: their statistics cell's mean flow becomes the bulk velocity and the
        rest of their velocity the random velocity w.  Below rho_off they return to
        free streaming with v + w."""
        self.kp_sw_E[0] = 0.0; self.kp_sw_E[1] = 0.0
        for p in range(self.n[None]):
            self.kp_sw[p] = ti.i8(0)
            if self.m[p] > 0 and self.dt_lev[self.lev_stat[p]] > 0:
                rc = self.rho_p[p]                      # statistics-cell density [g/cm^3]
                okp = self.kp_req[None] == 0 or self.kp_ok[p] == 1
                if self.kp[p] < 0.5 and rc > self.kp_par[0] and okp:
                    # bulk velocity = the statistics cell's mean flow, the rest is random
                    # motion (the whole cell switches together, so momentum is kept per
                    # cell; the per-particle energy difference m u.w is booked in kp_R)
                    ub = self.ubar[p]; wv = self.v[p] - ub
                    if ti.static(self.keep_kp_spin):
                        self.kvo[p] = self.v[p]
                    if self.kp_req[None] == 2:
                        # SPH pressure: each particle is a fluid element, so its random motion is
                        # its cell's thermal motion (not its own Maxwellian draw, whose scatter of
                        # +-80% would be pressure noise); the difference is booked in kp_R
                        s2 = self.kmH * ti.max(self.T_p[p], 2.7) * self.npg(self.f2[p], self.fi[p])
                        wn = ti.sqrt(3.0 * s2) * self.iso()
                        dEb = 0.5 * (wv.dot(wv) - wn.dot(wn)) + ub.dot(wv)
                        # returned to this step's newcomers only (kp_switch_fix), not to all
                        # kinetic-pressure particles - that put it mostly into the hot core
                        ti.atomic_add(self.kp_sw_E[0], ti.cast(self.m[p] * dEb, ti.f64))
                        ti.atomic_add(self.kp_sw_E[1], ti.cast(0.5 * self.m[p] * wn.dot(wn), ti.f64))
                        self.kp_sw[p] = ti.i8(1)
                        wv = wn
                    else:
                        ti.atomic_add(self.kp_R[None], ti.cast(self.m[p] * ub.dot(wv), ti.f64))
                        ti.atomic_add(self.kp_Rp[2], ti.cast(self.m[p] * ub.dot(wv), ti.f64))
                    self.kp[p] = 1.0; self.v[p] = ub; self.w[p] = wv
                    self.akp[p] = ti.Vector([0.0, 0.0, 0.0]); self.gkp[p] = ti.Matrix.zero(ti.f32, 3, 3)
                    self.ekp[p] = 0.0
                elif self.kp[p] > 0.5 and (rc < self.kp_par[1] or not okp):
                    # v + w has the energy of v and w plus m v.w: book it for the correction
                    ti.atomic_add(self.kp_R[None], -ti.cast(self.m[p] * self.v[p].dot(self.w[p]), ti.f64))
                    ti.atomic_add(self.kp_Rp[2], -ti.cast(self.m[p] * self.v[p].dot(self.w[p]), ti.f64))
                    self.v[p] += self.w[p]; self.w[p] = ti.Vector([0.0, 0.0, 0.0])
                    self.kp[p] = 0.0

    @ti.kernel
    def kp_collide(self):
        """Collisions of kinetic-pressure particles, each on its own (no energy passes
        between particles): the bulk velocity's deviation from the statistics cell's
        mean flow relaxes on the cell-crossing time, its energy going into w; rotation
        and vibration share energy with w (Larsen-Borgnakke for one particle, quantum
        heat capacities); chemistry; and w gets a random direction (isotropy)."""
        relax = self.kp_par[2]
        for p in range(self.n[None]):
            if self.kp[p] > 0.5 and self.m[p] > 0:
                dt = self.dt_lev[self.lev_stat[p]]
                if dt > 0:
                    T = ti.max(self.T_p[p], 2.7)
                    ui = self.npg(self.f2[p], self.fi[p])
                    sph = self.kp_req[None] == 2
                    if sph:                                 # the particle's own temperature
                        T = ti.max(self.w[p].dot(self.w[p]) / (3.0 * self.kmH * ui), 2.7)
                    # 1. bulk deviation -> random motion
                    v = self.v[p]; dev = v - self.ubar[p]
                    c = ti.sqrt(5.0 / 3.0 * self.kmH * T * ui)                          # km/s
                    fr = 1.0 - ti.exp(-relax * c * 1e5 * dt / (self.dx_lev[self.lev_stat[p]] * AU))
                    vn = v - fr * dev
                    dth = 0.5 * dev.dot(dev) * (1.0 - (1.0 - fr) * (1.0 - fr))
                    dk = 0.5 * (vn.dot(vn) - v.dot(v))
                    ti.atomic_add(self.kp_R[None], -ti.cast(self.m[p] * (dk + dth), ti.f64))
                    ti.atomic_add(self.kp_Rp[1], -ti.cast(self.m[p] * (dk + dth), ti.f64))
                    self.v[p] = vn
                    w2 = self.w[p].dot(self.w[p]) + 2.0 * dth
                    e = self.e[p]
                    # 2. internal degrees of freedom
                    z = self.zeta(T, self.f2[p], self.fi[p])
                    Ai = 0.5 * z * ui; Atr = 1.5 * ui
                    if Ai > 1e-6:
                        Ec = 0.5 * w2 + e
                        fint = self.beta_rv(Ai, Atr)
                        if sph:                             # fluid element: mean partition, no sampling noise
                            fint = Ai / (Ai + Atr)
                        e = Ec * fint; w2 = 2.0 * Ec * (1.0 - fint)
                    # 3. chemistry (as in collide_pairs, for one particle)
                    f2 = self.f2[p]; fi = self.fi[p]
                    cold = T < 700.0 and f2 > 0.99999 and fi < 1e-10
                    if self.chem_on == 1 and not cold:
                        rho = self.rho_p[p]
                        if sph and self.rho_k[p] > 0:
                            rho = self.rho_k[p]
                        nH = rho * self.X / m_H
                        ntot = rho / m_H * ui
                        chem0 = self.chem_e(f2, fi)
                        Eth = 0.5 * w2 + e
                        EthL = self.kmH * T * (0.75 * ui + 0.5 * z * ui)
                        Ts = self.energy_consistent_T(f2, fi, f2, fi, 0.5, 0.5, nH, T, EthL)
                        f2e, fie = self.equilibrium(nH, Ts)
                        f2n, fin = self.chem_relax(f2, fi, nH, ntot, Ts, dt, f2e, fie)
                        dE = self.chem_e(f2n, fin) - chem0
                        lam = 1.0
                        if dE > 0.5 * Eth:
                            lam = 0.5 * Eth / dE
                        dE *= lam
                        f2n = f2 + lam * (f2n - f2); fin = fi + lam * (fin - fi)
                        en = e
                        if f2n < f2:                        # destroyed molecules: rotation -> translation
                            en = e * f2n / ti.max(f2, 1e-12)
                        tr = 0.5 * w2 + (e - en)
                        s2 = ti.max((Eth - dE) / ti.max(Eth, 1e-30), 0.0)
                        w2 = 2.0 * tr * s2; e = en * s2
                        self.f2[p] = f2n; self.fi[p] = fin
                    self.e[p] = e
                    # 4. isotropy
                    self.w[p] = ti.sqrt(ti.max(w2, 0.0)) * self.iso()

    @ti.kernel
    def _kp_sw_scale(self, sc: ti.f32):
        for p in range(self.n[None]):
            if self.kp_sw[p] == 1:
                self.w[p] *= sc

    def enable_kp_spin(self):
        """--kp-spin on (before kp_switch compiles)"""
        self.kvo = ti.Vector.field(3, ti.f32, self.n_max)
        self.keep_kp_spin = True

    @ti.kernel
    def kp_keep_spin(self):
        """--kp-spin on: kp_switch gives a newcomer its statistics cell's mean flow, which drops the
        cell's own rotation.  Here the newcomers of each statistics cell (cell[], sorted by
        Hierarchy.collide_levels) get their own mean velocity plus the rigid rotation that carries their angular
        momentum before the switch, omega = I^-1 sum m q x v_before: momentum and angular momentum of the cell's
        newcomers are kept.  The energy comes out of the random motion of the same newcomers (never below a
        quarter of it: then less rotation is given).  A newcomer alone in its cell keeps the mean flow.
        One thread per cell, double precision, no atomics.  Runs after kp_switch and kp_switch_fix."""
        for s in range(self.n[None]):
            p0 = self.sorted[s]; c = self.cell[p0]
            if c >= 0 and self.starts[c] == s and self.counts[c] >= 2:
                cnt = self.counts[c]
                z3 = ti.Vector([0.0, 0.0, 0.0], ti.f64)
                M = ti.cast(0.0, ti.f64); r2 = ti.cast(0.0, ti.f64); xc = z3; V = z3
                x0 = self._v64(self.x[p0])
                for a in range(cnt):
                    p = self.sorted[s + a]
                    m = ti.cast(self.m[p], ti.f64); q = self._v64(self.x[p]) - x0
                    M += m; xc += m * q; r2 += m * q.dot(q); V += m * self._v64(self.kvo[p])
                xc /= M; V /= M; r2 = r2 / M - xc.dot(xc)
                if r2 > 0:
                    rs = ti.sqrt(r2); L = z3; I = ti.Matrix.zero(ti.f64, 3, 3)
                    Kw = ti.cast(0.0, ti.f64); K0 = ti.cast(0.0, ti.f64)
                    for a in range(cnt):
                        p = self.sorted[s + a]
                        f = ti.cast(self.m[p], ti.f64) / M; q = (self._v64(self.x[p]) - x0 - xc) / rs
                        L += f * q.cross(self._v64(self.kvo[p]) - V)
                        I += f * (q.dot(q) * ti.Matrix.identity(ti.f64, 3) - q.outer_product(q))
                        w = self._v64(self.w[p]); Kw += 0.5 * f * w.dot(w)
                        u = self._v64(self.v[p]); K0 += 0.5 * f * u.dot(u)
                    om = (I + 1e-9 * ti.Matrix.identity(ti.f64, 3)).inverse() @ L
                    A = ti.cast(0.0, ti.f64)
                    for a in range(cnt):
                        p = self.sorted[s + a]
                        d = om.cross((self._v64(self.x[p]) - x0 - xc) / rs)
                        A += 0.5 * ti.cast(self.m[p], ti.f64) / M * d.dot(d)
                    B = 0.5 * V.dot(V) - K0                 # bulk energy gained: B + lam^2 A
                    lam = ti.cast(0.0, ti.f64)
                    if A > 0:
                        lam = ti.sqrt(ti.min(ti.max((0.75 * Kw - B) / A, 0.0), 1.0))
                    g = B + lam * lam * A
                    if Kw > 0 and g <= 0.7500001 * Kw:
                        sc = ti.sqrt(1.0 - g / Kw)
                        for a in range(cnt):
                            p = self.sorted[s + a]
                            vn = V + lam * om.cross((self._v64(self.x[p]) - x0 - xc) / rs)
                            self.v[p] = ti.Vector([ti.cast(vn[k], ti.f32) for k in ti.static(range(3))])
                            self.w[p] = self.w[p] * ti.cast(sc, ti.f32)

    def kp_switch_fix(self):
        """SPH switch-on: the energy dropped when newcomers' velocities were split into the
        cell's mean flow and its thermal speed (their sub-cell motions) goes back into the
        random motion of the same newcomers.  Only what a floor holds back goes to kp_R."""
        dE, Ew = self.kp_sw_E.to_numpy()
        if Ew > 0 and dE != 0:
            s2 = max(1.0 + dE / Ew, 0.25)
            self._kp_sw_scale(float(np.sqrt(s2)))
            rem = dE - (s2 - 1.0) * Ew
            if rem != 0:
                self.kp_R[None] = float(self.kp_R[None]) + rem
                self.kp_Rp[2] = float(self.kp_Rp[2]) + rem
        self.kp_sw_last = (float(dE), float(Ew))

    @ti.kernel
    def kp_clear(self):
        for p in range(self.n[None]):
            self.kp_ok[p] = 0
            if self.kp[p] > 0.5:
                self.akp[p] = ti.Vector([0.0, 0.0, 0.0]); self.gkp[p] = ti.Matrix.zero(ti.f32, 3, 3)
                self.ekp[p] = 0.0

    @ti.kernel
    def kp_energy(self) -> ti.types.vector(2, ti.f64):
        """(sum of m |w|^2 / 2 over kinetic-pressure particles, their number)"""
        out = ti.Vector([0.0, 0.0], ti.f64)
        for p in range(self.n[None]):
            if self.kp[p] > 0.5 and self.m[p] > 0:
                out += ti.Vector([0.5 * ti.cast(self.m[p] * self.w[p].dot(self.w[p]), ti.f64), 1.0], ti.f64)
        return out

    @ti.kernel
    def kp_scale(self, s: ti.f32):
        for p in range(self.n[None]):
            if self.kp[p] > 0.5 and self.m[p] > 0:
                self.w[p] *= s

    @ti.kernel
    def set_rungs(self):
        """at a synchronisation point: every particle takes its level's rung"""
        for p in range(self.n[None]):
            self.rung[p] = self.s_lev[ti.max(self.lev_leaf[p], 0)]

    @ti.kernel
    def reassign_rungs(self, tau: ti.i32, tz: ti.i32):
        """particles whose step ends at integer time tau take their (possibly new)
        level's rung, limited to rungs synchronised now (2^tz divides tau)"""
        for p in range(self.n[None]):
            r = self.rung[p]
            if self.m[p] > 0 and tau % (1 << r) == 0:
                self.rung[p] = ti.min(self.s_lev[ti.max(self.lev_leaf[p], 0)], tz)

    @ti.kernel
    def min_rung(self) -> ti.i32:
        r = 62
        for p in range(self.n[None]):
            if self.m[p] > 0:
                ti.atomic_min(r, self.rung[p])
        return r

    @ti.kernel
    def drop_idle_cells(self):
        """particles whose statistics level does not collide this sub-step take no
        part in the pairing (their collision-cell ids would be stale)"""
        for p in range(self.n[None]):
            if self.dt_lev[ti.max(self.lev_stat[p], 0)] <= 0:
                self.cell[p] = -1

    @ti.kernel
    def count_nonfinite(self) -> ti.i32:
        bad = 0
        for p in range(self.n[None]):
            ok = 1
            for k in ti.static(range(3)):
                if not (ti.abs(self.x[p][k]) < 1e30 and ti.abs(self.v[p][k]) < 1e30):
                    ok = 0
            if not (ti.abs(self.e[p]) < 1e30 and ti.abs(self.m[p]) < 1e30):
                ok = 0
            if ok == 0:
                bad += 1
        return bad

    FIELDS = ("x", "v", "e", "f2", "fi", "m", "rad", "w", "kp", "xr")

    def get_state(self):
        n = self.n[None]
        return {k: getattr(self, k).to_numpy()[:n] for k in self.FIELDS}

    def set_state(self, st):
        n = len(st["m"]); self.n[None] = n
        for k in self.FIELDS:
            if k not in st:                      # older checkpoints: no kinetic-pressure state
                st = dict(st); st[k] = np.zeros((n, 3) if k in ("w", "xr") else n, np.float32)
            a = st[k].astype(np.float32)
            full = np.zeros((self.n_max,) + a.shape[1:], np.float32); full[:n] = a
            getattr(self, k).from_numpy(full)

    def compact(self):
        """drop particles flagged as escaped (m = 0)"""
        st = self.get_state(); keep = st["m"] > 0
        self.set_state({k: v[keep] for k, v in st.items()})
        return int((~keep).sum())

    def measure(self):
        """Statistics of the particles: T (translational), T_int (from the internal
        energy), P/rho, composition, specific energies."""
        n = self.n[None]
        v = self.v.to_numpy()[:n].astype(np.float64); m = self.m.to_numpy()[:n].astype(np.float64)
        e = self.e.to_numpy()[:n].astype(np.float64)
        f2 = self.f2.to_numpy()[:n].astype(np.float64); fi = self.fi.to_numpy()[:n].astype(np.float64)
        w = m / m.sum()
        vc = (w[:, None] * v).sum(0)
        P_over_rho = (w * ((v - vc) ** 2).sum(1)).sum() / 3.0 * KMS2      # = n k T / rho
        F2 = (w * f2).sum(); FI = (w * fi).sum()
        imu = self.X * (0.5 * F2 + (1 - F2 - FI) + 2 * FI) + self.Y / 4
        T = P_over_rho / (k_B / m_H * imu)
        eint = (w * e).sum() * KMS2
        # internal temperature: invert per-gram internal energy table
        Tg = np.geomspace(2, 1e6, 3000)
        ei = mp.internal_energy(Tg, F2, self.X, self.ortho_para)
        T_int = np.interp(eint, ei, Tg) if F2 > 1e-6 else np.nan
        chem = (w * (self.eD * (1 - f2 - fi) + (self.eD + self.eI) * fi)).sum() * KMS2
        return dict(T=T, T_int=T_int, P_over_rho=P_over_rho, f2=F2, fi=FI,
                    e_tr=1.5 * P_over_rho, e_int=eint, e_chem=chem,
                    u=1.5 * P_over_rho + eint + chem)
