# --kp-spin on, --sph-reach K, --kp-split-rho (30 Dec), through the real kernels, no gravity.
#   python tools/t_kpspin.py     env STARSIM_ARCH (default cpu)
# A. rotating warm gas switches to the kinetic-pressure mode at once: total angular momentum, momentum and energy before
#    and after, kp_keep_spin off (must lose spin: the test can fail) and on.
# B. thin gas (2 particles per coarsest cell): share of particles that qualify for the mode, neighbour number and density
#    against a direct search, momentum of the pair forces; --sph-reach 1 (most must fail to qualify) and 4, list and cell search.
# C. needs_split: with --kp-split-rho only gas above it is split.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, taichi as ti
from scipy.spatial import cKDTree
ti.init(arch=getattr(ti, os.environ.get('STARSIM_ARCH', 'cpu')), random_seed=1, log_level=ti.ERROR)
from starsim.dsmc import Gas
from starsim.hierarchy import Hierarchy
from starsim.sph import KPSPH, RHO_UNIT
from starsim.constants import yr
N = 40000; g = Gas(3 * N); g.pair_fix = True; g.enable_kp_spin(); g.enable_coll_angmom()
H = Hierarchy(g, N=16, L=32.0, max_levels=1, radiation=False, gravity=False)
H.kp_scheme = 2; H.sph_nlist = True; H.kp_on = True; H.kp_rho_on = 1e-30; H.kp_rho_off = 1e-31
c = np.array(H.root.lo_f[None]) + 16.0; rng = np.random.default_rng(0); bad = 0
def put(f, a):
    b = f.to_numpy(); b[:g.n[None]] = a; f.from_numpy(b)
def get(f): return f.to_numpy()[:g.n[None]].astype(float)
def check(ok, txt):
    global bad
    bad += not ok; print(('  PASS  ' if ok else '  FAIL  ') + txt, flush=True)
def load(n, half):
    g.init_uniform(n, 50.0, 1.0, 0.0, e_frac=1.0, seed=3)
    x = rng.uniform(-half, half, (n, 3)); put(g.x, (c + x).astype(np.float32)); put(g.m, 1e-6); put(g.kp, 0); put(g.w, 0.0); g.kp_R[None] = 0.0
    H.deposit(); H.root.particle_locals(*H.random_lattice(), H.M)
    return x
def totals():
    m, x, v, w, e = get(g.m), get(g.x) - c, get(g.v), get(g.w), get(g.e)
    return (m[:, None] * np.cross(x, v)).sum(0), (m[:, None] * v).sum(0), (m * (0.5 * (v ** 2).sum(1) + 0.5 * (w ** 2).sum(1) + e)).sum() + float(g.kp_R[None])
print('A. switch-on of rotating gas (10 and 40 particles per cell of 2 AU)')
keep = g.kp_keep_spin
for half in (12.5, 8.0):
    for on in (0, 1):
        x = load(N, half); g.kp_keep_spin = keep if on else (lambda: None)
        put(g.v, (get(g.v) + 0.15 * np.cross([0, 0, 1.0], x)).astype(np.float32))
        H.deposit(); H.kp_setup(); H.kp_forces(); L0, P0, E0 = totals(); H.collide_levels([1e-9 * yr]); L1, P1, E1 = totals()
        k = get(g.kp).mean(); pt = N * 1e-6 * 0.4
        dL = (L1 - L0)[2] / L0[2]; dP = np.linalg.norm(P1 - P0) / pt
        print(f"  half-width {half:4g} AU, keep spin {'on ' if on else 'off'}: in the mode {100*k:.1f}%, Lz {100*dL:+.3f}%, momentum {dP:.1e}, energy {E1/E0-1:+.1e}")
        if on: check(abs(dL) < 0.002 and dP < 1e-3 and abs(E1 / E0 - 1) < 1e-4 and k > 0.95, 'kept')
        else: check(abs(dL) > 0.004, 'the test sees the loss without it')
print('B. thin gas, 2 particles per coarsest cell'); n = 2 * 14 ** 3
for reach, nl in ((1, 1), (4, 1), (4, 0)):
    x = load(n, 14.0); put(g.kp, 1); u = rng.normal(size=(n, 3)); put(g.w, u / np.linalg.norm(u, axis=1)[:, None]); put(g.v, 0.0)
    H.sph = KPSPH(g, H.max_levels, H.N, n_ngb=64); H.sph.reach = reach; H.sph_nlist = bool(nl); H.sph.need_smooth = False
    H.deposit(); H.kp_setup()
    for _ in range(6): H.kp_forces()
    s = H.sph; h = get(s.h); xx = get(g.x); r = np.abs(x).max(1) < 8
    T = cKDTree(xx); nb = T.query_ball_point(xx, 2 * h, return_length=True); cnt = get(s.cnt)
    i = np.where(r)[0][:300]; rho = np.array([sum(1e-6 * 21 / (16 * np.pi * h[a] ** 3) * (1 - q / 2) ** 4 * (1 + 2 * q) for q in np.linalg.norm(xx[T.query_ball_point(xx[a], 2 * h[a])] - xx[a], axis=1) / h[a]) for a in i])
    er = np.abs(get(s.rho)[i] / rho - 1).max(); F = get(g.akp) * 1e-6; mom = np.linalg.norm(F.sum(0)) / np.abs(F).sum(); ok = (get(g.kp_ok) == 1)[r].mean()
    print(f"  reach {reach}, {'list' if nl else 'cell search'}: qualify {100*ok:.0f}%, neighbours median {np.median(cnt[r]):.0f} (largest difference from the direct search {np.abs(cnt-nb).max():.0f}), density error {er:.1e}, net force {mom:.1e}", flush=True)
    check(np.abs(cnt - nb).max() <= 1 and er < 1e-4 and mom < 1e-5 and (ok > 0.99 if reach == 4 else ok < 0.6), 'as expected')
print('C. splitting threshold')
@ti.kernel
def nsplit() -> ti.i32:
    s = 0
    for p in range(g.n[None]): s += g.needs_split(p, 1e-9, 0.0)
    return s
load(N, 12.5); g.kp_msplit[None] = 1e-7; g.T_p.fill(50.0); put(g.rho_p, np.where(np.arange(N) < N // 4, 1e-12, 1e-18)); H.kp_setup()
for lim, want in ((0.0, N), (1e-13, N // 4)):
    g.kp_rsplit[None] = lim; k = nsplit(); check(k == want, f'threshold {lim:g}: {k} of {N} want a split (expected {want})')
print('PASS' if not bad else f'FAIL ({bad})')
