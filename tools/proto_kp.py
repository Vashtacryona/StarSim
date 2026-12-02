import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
"""Prototype for option 3 ("kinetic pressure") against the current particle method
(DSMC), in one dimension with 3-D velocities, gravity-free, monatomic gas (gamma 5/3
must come out of the particles, it is not put in).

  dsmc : particles move with their full velocity; random partners in a cell collide
         (pair velocities re-drawn isotropically, momentum and energy conserved)
  kp   : particles move with a bulk velocity vb; each also carries a random velocity
         dv (3-D) that does not move it.  The mesh sums the momentum flux of the
         particles, Pi = sum m [(vb - u)^2 + dv_x^2] / V, and pushes the bulk motion
         with -grad(Pi)/rho.  A converging flow stretches dv_x (d dv_x/dt = -dv_x du/dx,
         the peculiar-velocity term of the Boltzmann equation).  Collisions: each
         particle's dv is re-oriented at random (isotropy, no energy exchange between
         particles), and its bulk deviation vb - u relaxes towards the local mean
         flow on the cell-crossing time, its energy going into dv (this is where a
         shock makes entropy).

Units: box [0, 1], reflecting walls.  Tests:
  sod    : Sod shock tube (rho 1/0.125, P 1/0.1) vs the exact solution at t = 0.2
  strong : pressure ratio 1e4 (strong shock, like an accretion shock)
  hot    : hot slab (2T, rho/2, equal pressure), time step 1/20 of the CFL step
"""
import sys, numpy as np

rng = np.random.default_rng(1)
GAM = 5.0 / 3.0


# ----------------------------------------------------------- exact Riemann solver
def exact(rl, ul, pl, rr, ur, pr, x, t, x0=0.5, g=GAM):
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    def f(p, rk, pk, ck):
        if p > pk:
            A = 2 / ((g + 1) * rk); B = (g - 1) / (g + 1) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        return 2 * ck / (g - 1) * ((p / pk) ** ((g - 1) / (2 * g)) - 1)
    lo, hi = 1e-10, 10 * max(pl, pr)
    for _ in range(200):
        pm = 0.5 * (lo + hi)
        if f(pm, rl, pl, cl) + f(pm, rr, pr, cr) + ur - ul > 0: hi = pm
        else: lo = pm
    um = 0.5 * (ul + ur) + 0.5 * (f(pm, rr, pr, cr) - f(pm, rl, pl, cl))
    out = np.zeros((len(x), 3))
    for i, xi in enumerate(x):
        s = (xi - x0) / t
        if s < um:                       # left of contact
            if pm > pl:
                rs = rl * ((pm / pl + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * pm / pl + 1))
                S = ul - cl * np.sqrt((g + 1) / (2 * g) * pm / pl + (g - 1) / (2 * g))
                out[i] = (rl, ul, pl) if s < S else (rs, um, pm)
            else:
                rs = rl * (pm / pl) ** (1 / g); cs = cl * (pm / pl) ** ((g - 1) / (2 * g))
                if s < ul - cl: out[i] = (rl, ul, pl)
                elif s > um - cs: out[i] = (rs, um, pm)
                else:
                    u = 2 / (g + 1) * (cl + (g - 1) / 2 * ul + s); c = 2 / (g + 1) * (cl + (g - 1) / 2 * (ul - s))
                    r = rl * (c / cl) ** (2 / (g - 1)); out[i] = (r, u, pl * (c / cl) ** (2 * g / (g - 1)))
        else:
            if pm > pr:
                rs = rr * ((pm / pr + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * pm / pr + 1))
                S = ur + cr * np.sqrt((g + 1) / (2 * g) * pm / pr + (g - 1) / (2 * g))
                out[i] = (rr, ur, pr) if s > S else (rs, um, pm)
            else:
                rs = rr * (pm / pr) ** (1 / g); cs = cr * (pm / pr) ** ((g - 1) / (2 * g))
                if s > ur + cr: out[i] = (rr, ur, pr)
                elif s < um + cs: out[i] = (rs, um, pm)
                else:
                    u = 2 / (g + 1) * (-cr + (g - 1) / 2 * ur + s); c = 2 / (g + 1) * (cr - (g - 1) / 2 * (ur - s))
                    r = rr * (c / cr) ** (2 / (g - 1)); out[i] = (r, u, pr * (c / cr) ** (2 * g / (g - 1)))
    return out


# --------------------------------------------------------------------- particles
def setup(N, ppc, regions):
    """regions: list of (x0, x1, rho, T) with T = P/rho; equal-mass particles"""
    mtot = sum((b - a) * r for a, b, r, T in regions)
    n = N * ppc
    m = mtot / n
    xs, Ts = [], []
    for a, b, r, T in regions:
        k = int(round((b - a) * r / m))
        xs.append(a + (b - a) * (np.arange(k) + rng.random(k)) / k)     # quiet start
        Ts.append(np.full(k, T))
    x = np.concatenate(xs); T = np.concatenate(Ts)
    dv = rng.normal(0, 1, (len(x), 3)) * np.sqrt(T)[:, None]            # <dv_x^2> = P/rho
    dv -= dv.mean(0)
    return x, np.full(len(x), m), np.zeros(len(x)), dv


def cic(x, N):
    """cell index and weights for cell-centred CIC (reflecting walls)"""
    s = x * N - 0.5
    i0 = np.floor(s).astype(int); w1 = s - i0
    i1 = i0 + 1
    i0c = np.clip(i0, 0, N - 1); i1c = np.clip(i1, 0, N - 1)
    return i0c, i1c, 1 - w1, w1


def deposit(x, q, N):
    i0, i1, w0, w1 = cic(x, N)
    return np.bincount(i0, w0 * q, N) + np.bincount(i1, w1 * q, N)


def interp(f, x, N):
    i0, i1, w0, w1 = cic(x, N)
    return f[i0] * w0 + f[i1] * w1


def fields(x, m, vb, dv, N, mode):
    dx = 1.0 / N
    M = deposit(x, m, N); rho = M / dx
    if mode == "kp":
        u = deposit(x, m * vb, N) / np.maximum(M, 1e-30)
        up = interp(u, x, N)
        Pi = deposit(x, m * ((vb - up) ** 2 + dv[:, 0] ** 2), N) / dx
        E3 = deposit(x, m * (dv ** 2).sum(1), N) / dx
    else:
        v = vb[:, None] * np.array([1, 0, 0]) + dv          # dsmc: full velocity in dv+vb
        u = deposit(x, m * v[:, 0], N) / np.maximum(M, 1e-30)
        up = interp(u, x, N)
        Pi = deposit(x, m * (v[:, 0] - up) ** 2, N) / dx
        E3 = deposit(x, m * ((v - np.c_[up, 0 * up, 0 * up]) ** 2).sum(1), N) / dx
    P = Pi
    T = np.where(rho > 0, E3 / 3 / np.maximum(rho, 1e-30), 0)          # isotropic "temperature"
    return rho, u, P, T, up


def energy(m, vb, dv, mode):
    if mode == "kp":
        return 0.5 * (m * vb ** 2).sum() + 0.5 * (m * (dv ** 2).sum(1)).sum()
    v = vb[:, None] * np.array([1, 0, 0]) + dv
    return 0.5 * (m * (v ** 2).sum(1)).sum()


def rot_random(dv):
    """random 3-D re-orientation of each vector (length kept)"""
    s = np.linalg.norm(dv, axis=1)
    d = rng.normal(size=dv.shape); d /= np.linalg.norm(d, axis=1)[:, None]
    return d * s[:, None]


def step_kp(x, m, vb, dv, N, dt, relax):
    dx = 1.0 / N
    rho, u, P, T, up = fields(x, m, vb, dv, N, "kp")
    # pressure force at faces (walls: no flux gradient), interpolated to particles
    Pg = np.r_[P[0], P, P[-1]]; rg = np.r_[rho[0], rho, rho[-1]]
    af = -(Pg[1:] - Pg[:-1]) / dx / np.maximum(0.5 * (rg[1:] + rg[:-1]), 1e-30)   # N+1 faces
    af[0] = af[-1] = 0.0
    s = x * N; f0 = np.clip(np.floor(s).astype(int), 0, N - 1); w = s - f0
    a = af[f0] * (1 - w) + af[f0 + 1] * w
    # divergence of the mesh flow at cell centres, stretching of dv_x
    uf = np.r_[0.0, 0.5 * (u[1:] + u[:-1]), 0.0]
    div = (uf[1:] - uf[:-1]) / dx
    E_start = energy(m, vb, dv, "kp")
    dv[:, 0] *= np.exp(-interp(div, x, N) * dt)
    vb += a * dt
    x += vb * dt
    lo = x < 0; x[lo] = -x[lo]; vb[lo] = -vb[lo]
    hi = x > 1; x[hi] = 2 - x[hi]; vb[hi] = -vb[hi]
    # collisions: bulk deviations relax on the cell-crossing time, energy -> dv
    rho, u, P, T, up = fields(x, m, vb, dv, N, "kp")
    c = np.sqrt(GAM * np.maximum(interp(T, x, N), 1e-12))
    f = 1 - np.exp(-relax * c * dt / dx)
    dev = vb - up
    dE = 0.5 * m * dev ** 2 * (1 - (1 - f) ** 2)
    vb -= f * dev
    e3 = 0.5 * m * (dv ** 2).sum(1)
    dv *= np.sqrt(1 + dE / np.maximum(e3, 1e-30))[:, None]
    dv[:] = rot_random(dv)
    # the mesh's compression heating and pressure work, and the relaxation towards the
    # interpolated mean flow, conserve energy only up to discretisation noise: the
    # step's net error goes into (or out of) the thermal energy of all particles alike
    R = E_start - energy(m, vb, dv, "kp")
    eth = 0.5 * (m * (dv ** 2).sum(1)).sum()
    dv *= np.sqrt(max(1 + R / eth, 0.0))
    return x, vb, dv


def step_dsmc(x, m, vb, dv, N, dt, cap):
    """vb holds 0 (all motion in dv, 3-D, x-component moves the particle);
    cap > 0: collision probability per pair capped at cap * g dt / separation"""
    dx = 1.0 / N
    x += dv[:, 0] * dt
    lo = x < 0; x[lo] = -x[lo]; dv[lo, 0] = -dv[lo, 0]
    hi = x > 1; x[hi] = 2 - x[hi]; dv[hi, 0] = -dv[hi, 0]
    cell = np.clip((x * N).astype(int), 0, N - 1)
    o = np.lexsort((rng.random(len(x)), cell))
    cs = cell[o]
    same = cs[0:-1:2] == cs[1::2]
    i = o[0:-1:2][same]; j = o[1::2][same]
    V = 0.5 * (dv[i] + dv[j]); g = dv[i] - dv[j]; gn = np.linalg.norm(g, axis=1)
    ok = np.ones(len(i), bool)
    if cap > 0:
        sep = np.abs(x[i] - x[j]) + 1e-9
        ok = rng.random(len(i)) < np.minimum(1.0, cap * gn * dt / sep)
    d = rng.normal(size=g.shape); d /= np.linalg.norm(d, axis=1)[:, None]
    gp = d * gn[:, None]
    dv[i[ok]] = V[ok] + 0.5 * gp[ok]; dv[j[ok]] = V[ok] - 0.5 * gp[ok]
    return x, vb, dv


def run(test, mode, N=200, ppc=64, relax=1.0, cap=0.0, out=None):
    if test == "sod":
        reg = [(0, 0.5, 1.0, 1.0), (0.5, 1.0, 0.125, 0.8)]; tend = 0.2
    elif test == "strong":
        reg = [(0, 0.5, 1.0, 1.0), (0.5, 1.0, 1.0, 1e-4)]; tend = 0.1
    else:   # hot slab in the middle: T 2 / rho 0.5 inside, T 1 / rho 1 outside
        reg = [(0, 0.45, 1.0, 1.0), (0.45, 0.55, 0.5, 2.0), (0.55, 1.0, 1.0, 1.0)]; tend = 2.0
    x, m, vb, dv = setup(N, ppc, reg)
    if mode == "dsmc":
        dv[:, 0] += vb; vb[:] = 0
    E0 = energy(m, vb, dv, mode); t = 0.0
    hist = []
    while t < tend - 1e-12:
        rho, u, P, T, _ = fields(x, m, vb, dv, N, mode)
        c = np.sqrt(GAM * np.maximum(T.max(), 1e-12))
        dt = 0.3 / N / (np.abs(u).max() + c)
        if test == "hot":
            dt /= 20.0                 # tiny steps, as deep in a collapsing core
        dt = min(dt, tend - t)
        if mode == "kp":
            x, vb, dv = step_kp(x, m, vb, dv, N, dt, relax)
        else:
            x, vb, dv = step_dsmc(x, m, vb, dv, N, dt, cap)
        t += dt
        if test == "hot" and (len(hist) == 0 or t >= hist[-1][0] + 0.1 - 1e-9):
            rho, u, P, T, _ = fields(x, m, vb, dv, N, mode)
            xc = (np.arange(N) + 0.5) / N
            w = np.abs(xc - 0.5) < 0.05
            hist.append((t, (rho[w] * T[w]).sum() / rho[w].sum()))
    rho, u, P, T, _ = fields(x, m, vb, dv, N, mode)
    dE = (energy(m, vb, dv, mode) - E0) / E0
    return rho, u, P, T, dE, hist


if __name__ == "__main__":
    test = sys.argv[1]; mode = sys.argv[2]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    extra = float(sys.argv[4]) if len(sys.argv) > 4 else (1.0 if mode == "kp" else 0.0)
    rho, u, P, T, dE, hist = run(test, mode, N=N, relax=extra if mode == "kp" else 1.0,
                                 cap=extra if mode == "dsmc" else 0.0)
    xc = (np.arange(N) + 0.5) / N
    print(f"{test} {mode} N={N} param={extra}: energy change {dE:+.2e}")
    if test in ("sod", "strong"):
        ex = exact(1.0, 0.0, 1.0, *( (0.125, 0.0, 0.1) if test == "sod" else (1.0, 0.0, 1e-4)), xc,
                   0.2 if test == "sod" else 0.1)
        for name, a, b in (("rho", rho, ex[:, 0]), ("u", u, ex[:, 1]), ("P", P, ex[:, 2])):
            print(f"  L1 error {name}: {np.abs(a - b).mean() / np.abs(b).mean():.3f}")
        np.save(f"proto_{test}_{mode}_{extra:g}.npy", np.c_[xc, rho, u, P, ex])
    else:
        for t, Th in hist[::2]:
            print(f"  t={t:4.2f}  T(hot slab) = {Th:.3f}   (excess {Th - 1:.3f}; start 1.0, no conduction keeps ~1)")
        np.save(f"proto_hot_{mode}_{extra:g}.npy", np.array(hist))
