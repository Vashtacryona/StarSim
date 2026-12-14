# Tests of --sph-balsara (shear switch on the SPH pair viscosity; 13 Dec), through the real SPH kernels,
# no mesh gravity, no collisions (gas with gamma = 5/3).
#   python tools/t_balsara.py            env STARSIM_ARCH (default cpu), PARTS=ABCD, NRING, ORBITS, NSHOCK
# A  factor f in exact flows on disordered particles: solid rotation, uniform shear, Kepler (want ~0),
#    uniform compression (want ~1), and compression + rotation (|div| / (|div| + |curl|)).
# B  one force evaluation in shear: viscous heating on / off, momentum and energy balance of the pair
#    forces, list against cell search; switch off = factor 1 everywhere reproduces the original.
# C  two colliding streams (a strong shock): post-shock density and temperature, on / off / exact.
# D  a gas ring orbiting a point mass: heating, and spread of specific angular momentum, on / off.
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
import numpy as np, taichi as ti
ti.init(arch=getattr(ti, _o.environ.get('STARSIM_ARCH', 'cpu')), random_seed=1)
from starsim.dsmc import Gas
from starsim.hierarchy import Hierarchy
from starsim.constants import yr
PARTS = _o.environ.get('PARTS', 'ABCD')
KY = 0.2109                              # km/s -> AU/yr
NRING = int(_o.environ.get('NRING', '40000')); NSHOCK = int(_o.environ.get('NSHOCK', '60000'))
ORBITS = float(_o.environ.get('ORBITS', '1')); NMAX = max(NRING, NSHOCK, 60000) + 10
g = Gas(NMAX)
H = Hierarchy(g, N=16, L=32.0          # 2 AU cells: h may grow to 1 AU
              , max_levels=1, radiation=False, gravity=False)
H.kp_scheme = 2; H.sph_nlist = True; H.kp_on = True; H.kp_rho_on = 0.0; H.kp_rho_off = -1.0
lo = np.array(H.root.lo_f[None]); c = lo + 16.0
rng = np.random.default_rng(0)
ok_all = True
def verdict(name, ok, txt):
    global ok_all
    ok_all &= bool(ok); print(f"  {'PASS' if ok else 'FAIL'}  {name}: {txt}", flush=True)

def load(x, v, s2):
    """particles at c + x [AU] with bulk velocity v [km/s], 1-D random speed^2 s2 [(km/s)^2], no internal energy"""
    n = len(x)
    g.init_uniform(n, 50.0, 1.0, 0.0, e_frac=1.0)
    def put(f, a):
        b = f.to_numpy(); b[:n] = a; f.from_numpy(b)
    put(g.x, (c + x).astype(np.float32)); put(g.m, 1e-6); put(g.v, 0.0)
    H.sph = None if getattr(H, 'sph', None) is None else H.sph
    H.deposit(); H.kp_setup(); H.kp_forces(); H.collide_levels([1e-6 * yr]); H.deposit()
    u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    put(g.x, (c + x).astype(np.float32)); put(g.v, v); put(g.e, 0.0)
    put(g.w, u * np.sqrt(3 * np.broadcast_to(s2, n))[:, None])
    put(g.kp, 1); g.kp_R[None] = 0.0
    H.sph.h_floor = 0.02                 # x 2 AU: no floor on h in these tests
    H.sph.need_smooth = False; H.sph.alpha, H.sph.beta = 1.0, 2.0
    for _ in range(8):
        forces(False)                    # settle the smoothing lengths
    nb = np.median(H.sph.cnt.to_numpy()[:n])
    if not 45 < nb < 90: print(f'  WARNING: median neighbour number {nb:.0f}')
    return n
def forces(bal):
    H.sph_balsara = bool(bal); H.deposit(); H.kp_forces()
A = lambda f, n: f.to_numpy()[:n].astype(float)

def glass(n, half):
    """disordered but even: jittered grid in a cube of half-width `half`"""
    k = int(round(n ** (1 / 3))); q = (np.arange(k) + 0.5) / k * 2 - 1
    X = np.stack(np.meshgrid(q, q, q, indexing='ij'), -1).reshape(-1, 3) * half
    return X + rng.uniform(-0.3, 0.3, X.shape) * 2 * half / k

if 'A' in PARTS or 'B' in PARTS:
    X = glass(40000, 9.0); X = X[np.linalg.norm(X, axis=1) < 9.0]
    R = np.linalg.norm(X, axis=1); inner = R < 5.0
    z0 = np.zeros(len(X)); rot = np.stack([-X[:, 1], X[:, 0], z0], 1)
    shear = np.stack([0.5 * X[:, 1], z0, z0], 1)
    rc = np.hypot(X[:, 0], X[:, 1]) + 1e-9; kep = rot * (np.maximum(rc, 2.0) ** -1.5)[:, None] * 3.0
if 'A' in PARTS:
    print("== A. factor f in exact flows (median, 95th percentile, inner particles)", flush=True)
    sel2 = inner & (rc > 3.0)
    for name, v, sel, lo_, hi_ in [('solid rotation', 0.5 * rot, inner, None, 0.02), ('uniform shear', shear, inner, None, 0.02),
                                   ('Kepler shear', kep, sel2, None, 0.1), ('compression', -0.5 * X, inner, 0.95, None),
                                   ('slow compression + rotation', -0.01 * X + 0.01 * rot, inner, 0.55, 0.65),
                                   ('expansion + rotation', 0.5 * X + 0.5 * rot, inner, 0.55, 0.65),
                                   ('shock-like compression + rotation', -2.0 * X + 2.0 * rot, inner, 0.95, None)]:
        n = load(X, v, 1.0); forces(True); f = A(H.sph.bal, n)[sel]
        md, p5, p95 = np.median(f), np.percentile(f, 5), np.percentile(f, 95)
        ok = (hi_ is None or p95 < hi_) and (lo_ is None or p5 > lo_)
        verdict(name, ok, f"f median {md:.4f}, 5-95% {p5:.4f}..{p95:.4f}")     # comp.+rot.: 1.5/(1.5+1) = 0.6
if 'B' in PARTS:
    print("== B. one force evaluation", flush=True)
    n = load(X, shear * 4, 1.0)
    def ev(bal, al, be, nl=True):
        H.sph_nlist = nl; H.sph.alpha, H.sph.beta = al, be; H.sph.relax_passes = 0; H.sph_relax = 0
        forces(bal)
        r = A(g.akp, n), A(g.ekp, n), A(g.m, n), A(g.v, n)
        H.sph.alpha, H.sph.beta = 1.0, 2.0; H.sph_nlist = True; H.sph_relax = 3
        return r
    a0, e0, m, v = ev(False, 0.0, 0.0); a1, e1, _, _ = ev(False, 1.0, 2.0); a1b, e1b, _, _ = ev(False, 1.0, 2.0)
    a2, e2, _, _ = ev(True, 1.0, 2.0); a3, e3, _, _ = ev(True, 1.0, 2.0, False)
    q_off = (m * (e1 - e0))[inner].sum(); q_on = (m * (e2 - e0))[inner].sum()
    verdict('viscous heating in shear', q_on < 0.1 * q_off, f"on / off = {q_on / q_off:.4f}")
    P = np.abs((m[:, None] * a2).sum(0)).max() / (m[:, None] * np.abs(a2)).sum()
    W = ((m * (v * a2).sum(1)).sum() + (m * e2).sum()) / (m * np.abs((v * a2).sum(1))).sum()
    verdict('momentum, energy of the pair forces', P < 1e-5 and abs(W) < 1e-4, f"|sum m a| {P:.1e}, sum m(v.a + de/dt) {W:+.1e} (relative)")
    rel = lambda p, q: np.abs(p - q).max() / np.abs(p).max()
    verdict('list = cell search (switch on)', rel(a2, a3) < 1e-4, f"max difference {rel(a2, a3):.1e} (original with itself {rel(a1, a1b):.1e})")
    H.sph.bal.fill(1.0); H.sph._forces(1, 1); af = A(g.akp, n)
    verdict('factor 1 = original', rel(a1, af) < 1e-4, f"max difference {rel(a1, af):.1e}")

@ti.kernel
def drift(d: ti.f32):
    for p in range(g.n[None]):
        g.x[p] += g.v[p] * d
@ti.kernel
def ext(GM: ti.f32, h: ti.f32):          # point mass at the box centre; GM [AU (km/s)^2], h [yr]
    cc = H.root.lo_f[None] + 16.0
    for p in range(g.n[None]):
        d = g.x[p] - cc; r = ti.max(d.norm(), 0.5)
        g.v[p] -= GM * d / (r * r * r) * h * KY
def step(dt, bal, GM=0.0):
    if GM: ext(GM, 0.5 * dt)
    H.root.kick_rung(0, dt); drift(dt * KY); forces(bal); H.root.kick_rung(0, dt)
    if GM: ext(GM, 0.5 * dt)

if 'C' in PARTS:
    print("== C. colliding streams (strong shock, gamma 5/3)", flush=True)
    V = 5.0; s2 = 0.5; cs = np.sqrt(5 / 3 * s2)
    # exact: piston at speed V into gas at rest with sound speed cs: shock speed S in the gas frame
    S = (4 / 3 * V + np.sqrt((4 / 3 * V) ** 2 + 4 * cs ** 2)) / 2; M2 = (S / cs) ** 2
    rr = (8 / 3 * M2) / (2 / 3 * M2 + 2); TT = (10 / 3 * M2 - 2 / 3) * (2 / 3 * M2 + 2) / (64 / 9 * M2)
    X = glass(NSHOCK, 7.5); tend = 4.5        # yr; layer ~1.6 AU each side, ~4 smoothing lengths
    print(f"  exact: density x{rr:.3f}, temperature x{TT:.2f}")
    out = {}
    for shr in (0.0, 0.5):               # second case: the same shock with strong shear along the front
        for bal in (False, True):
            v = np.zeros_like(X); v[:, 0] = -V * np.sign(X[:, 0]); v[:, 1] = shr * X[:, 0]
            n = load(X, v, s2); rho0 = np.median(A(H.sph.rho, n)[np.linalg.norm(X, axis=1) < 5])
            E0 = None; t = 0.0
            dt = 0.15 * np.median(A(H.sph.h, n)) / ((2 * cs + 6 * V) * KY)
            en = lambda: (A(g.m, n) * 0.5 * ((A(g.v, n) ** 2).sum(1) + (A(g.w, n) ** 2).sum(1))).sum()
            E0 = en(); forces(bal)
            while t < tend: step(dt, bal); t += dt
            x = A(g.x, n) - c; lay = (S - V) * KY * t; w = np.abs(x[:, 0]) < 0.6 * lay
            q = w & (np.abs(x[:, 1]) < 2) & (np.abs(x[:, 2]) < 2)
            far = (np.abs(x[:, 0]) > 0.3) & q        # deeper than one smoothing length beyond the contact
            d_ = np.median(A(H.sph.rho, n)[q]) / rho0; T_ = np.median((A(g.w, n) ** 2).sum(1)[q]) / 3 / s2
            mixed = np.mean(np.sign(X[far, 0]) != np.sign(x[far, 0])); out[shr, bal] = (d_, T_)
            print(f"  shear {shr:g}, switch {'on ' if bal else 'off'}: density x{d_:.3f}, temperature x{T_:.2f}, crossed the contact {100 * mixed:.1f}%, "
                  f"dE/E {en() / E0 - 1:+.1e}, " f"farthest particle {np.abs(x).max():.1f} AU", flush=True)
            if bal:
                tol = 0.10 if shr == 0 else 0.15
                o = out[shr, False]
                verdict(f'shock kept (shear {shr:g})', abs(d_ / rr - 1) < tol and abs(d_ / o[0] - 1) < 0.07 and (shr > 0 or abs(T_ / TT - 1) < tol),
                        f"density {100 * (d_ / rr - 1):+.1f}% of exact, {100 * (d_ / o[0] - 1):+.1f}% of switch off")

if 'D' in PARTS:
    print(f"== D. gas ring around a point mass, {ORBITS:g} orbits at 6 AU, {NRING} particles", flush=True)
    GM = 887.1                           # AU (km/s)^2 for 1 M_sun
    r = np.sqrt(rng.uniform(4.0 ** 2, 8.0 ** 2, NRING)); ph = rng.uniform(0, 2 * np.pi, NRING)
    HR = 0.05; s2 = GM / r * HR ** 2
    z = rng.normal(size=NRING) * HR * r
    X = np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)
    vp = np.sqrt(GM / r) * (1 + (z / r) ** 2) ** -0.75
    V = np.stack([-vp * np.sin(ph), vp * np.cos(ph), 0 * r], 1)
    P = 2 * np.pi * 6.0 / (np.sqrt(GM / 6.0) * KY); res = {}
    for mode in ('no viscosity', 'off', 'on', 'on, dt/3'):
        n = load(X, V, s2); bal = mode.startswith('on')
        if mode == 'no viscosity': H.sph.alpha = H.sph.beta = 0.0
        m = A(g.m, n)
        def st():
            x = A(g.x, n) - c; v = A(g.v, n); j = x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]
            th = 0.5 * (A(g.w, n) ** 2).sum(1); rr_ = np.maximum(np.linalg.norm(x, axis=1), 0.5)
            return j, (m * th).sum(), (m * (th + 0.5 * (v ** 2).sum(1) - GM / rr_)).sum() + float(g.kp_R[None])   # + booked floor corrections
        j0, T0, E0 = st(); forces(bal); t = 0.0
        dt = 0.15 * np.percentile(A(H.sph.h, n), 1) / (np.percentile(A(H.sph.vsig, n), 99) * KY)
        ns = int(np.ceil(ORBITS * P / dt)) * (3 if mode.endswith('/3') else 1); dt = ORBITS * P / ns
        for i in range(ns): step(dt, bal, GM)
        j1, T1, E1 = st(); dj = (j1 - j0) / j0
        res[mode] = (T1 / T0 - 1, dj.std())
        print(f"  {mode:12s}: {ns} steps, random energy x{T1 / T0:.4f}, rms change of specific ang. mom. {dj.std():.4f}, "
              f"total Lz {j1.sum() / j0.sum() - 1:+.1e}, dE/E {(E1 - E0) / abs(E0):+.1e}, farthest {np.abs(A(g.x, n) - c).max():.1f} AU", flush=True)
        if bal: verdict(f'energy ({mode})', abs(E1 - E0) < 1e-3 * abs(E0), f"dE/E {(E1 - E0) / abs(E0):+.1e}")
        if mode != 'no viscosity': verdict(f'Lz conserved ({mode})', abs(j1.sum() / j0.sum() - 1) < 1e-4, f"{j1.sum() / j0.sum() - 1:+.1e}")
    b = res['no viscosity'][0]; qoff = res['off'][0] - b; qon = res['on'][0] - b
    verdict('false heating of the ring', qon < 0.5 * qoff, f"above the no-viscosity ring: off {100 * qoff:+.1f}%, on {100 * qon:+.1f}% (ratio {qon / qoff:.2f})")
    if PARTS and 'D' in PARTS:
        dd = res['on, dt/3'][0] - res['on'][0]
        verdict('time step (3x shorter)', abs(dd) < 0.05, f"random energy differs by {100 * dd:+.1f}% of the start")
print("ALL PASS" if ok_all else "SOME FAILED")
