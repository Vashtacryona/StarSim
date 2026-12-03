# Symmetry of the nested-mesh gravity between two particles (3 Dec).  Energy is conserved
# only if the force of A on B is minus the force of B on A and both come from one pair
# energy (phi_A at B = phi_B at A).  From a checkpoint's level geometry, all particle
# masses are set to 0 except one source; the full gravity solve is done and the field is
# read at the probe, on the probe's own leaf level, exactly as the kick (centred difference,
# CIC) and potential_energy (phi, CIC) read it.  Then source and probe are swapped.
# Pairs are drawn
#   same level:   both on leaf level k (control: one FFT grid, symmetric G)
#   across:       probe on leaf k+1 (inside box k+1), source on leaf k at r = 1..8 cells of level k
# Reported per group and separation: force asymmetry |a_AB + a_BA| / mean |a|, potential
# asymmetry |phi_A(B) - phi_B(A)| / mean |phi|, and the force error against G m / r^2.
#   env CKPT_RUN, CKPT_FILE, STARSIM_ARCH=cuda, NPAIR (per bin, 40), GRAV_SPLIT=1, SEED,
#       GRAV_LEVELS=sum (--grav-levels sum: force from the kernel via gas.ag, potential and a
#       numpy check of the force from the summed level fields)
#   python tools\t_gpair.py
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, glob, time, numpy as np
from starsim.run import Simulation
from starsim.grid import CodeUnits

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
GSUM = _o.environ.get('GRAV_LEVELS', 'nested') != 'nested'
if GSUM:
    cfg['grav_levels'] = _o.environ['GRAV_LEVELS']
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
H.grav_split = _o.environ.get('GRAV_SPLIT', '0') == '1'
print('gravity split by particle:', H.grav_split, ' levels summed:', H.grav_sum, flush=True)
G = float(CodeUnits.G); N = H.N; n = g.n[None]
rng = np.random.default_rng(int(_o.environ.get('SEED', '1')))
NP = int(_o.environ.get('NPAIR', '40'))
gm = [(l.lo_f.to_numpy().astype(np.float64), float(l.dx)) for l in H.levels]
nl = len(gm)
X = g.x.to_numpy(); M = g.m.to_numpy(); m0 = float(np.median(M[:n][M[:n] > 0]))


def leaf(x):
    k0 = 0
    for k, (lo, dx) in enumerate(gm):
        c = np.floor((x - lo) / dx)
        if np.all((c >= 0) & (c < N)):
            k0 = k
    return k0


def cic(F, lo, dx, x):
    u = (x - lo) / dx - 0.5; b = np.floor(u).astype(np.int64); fr = u - b
    a = 0.0
    for o in np.ndindex(2, 2, 2):
        c = np.clip(b + np.array(o), 0, N - 1)
        a = a + np.prod(np.where(np.array(o) == 1, fr, 1 - fr)) * F[c[0], c[1], c[2]]
    return a


Xs = np.zeros_like(X); Ms = np.zeros_like(M)
H._phi_np, H._ext = {}, {}


def cicg(F, lo, dx, x):
    """sum mode: CIC read of potential and centred-difference acceleration on a ghost grid"""
    u = (x - lo) / dx - 0.5; b = np.floor(u).astype(np.int64); fr = u - b
    a = np.zeros(3); ph = 0.0
    for o in np.ndindex(2, 2, 2):
        c = np.clip(b + np.array(o) + 2, 1, N + 2); w = np.prod(np.where(np.array(o) == 1, fr, 1 - fr))
        ph += w * F[c[0], c[1], c[2]]
        for k in range(3):
            e = np.zeros(3, int); e[k] = 1; cp = c + e; cm = c - e
            a[k] += -w * (F[cp[0], cp[1], cp[2]] - F[cm[0], cm[1], cm[2]]) / (2 * dx)
    return a, ph


kchk = []


def field_at(src, probe):
    """acceleration [AU/yr^2] and potential at probe from a particle of mass m0 at src"""
    Xs[0] = src; Ms[:] = 0.0; Ms[0] = m0
    if GSUM:
        Xs[1] = probe; Ms[1] = 1e-20 * m0          # a massless-in-effect probe, so the kernel reads it
    g.x.from_numpy(Xs); g.m.from_numpy(Ms)
    H.deposit(stats=False); H._phi_np, H._ext = {}, {}; H.gravity()
    k = leaf(probe); l = H.levels[k]; lo, dx = gm[k]
    if GSUM:
        H.grav_gather(); ak = g.ag.to_numpy()[1].astype(np.float64)
        a = np.zeros(3); ph = 0.0
        for kk in range(k + 1):
            F = (H.levels[kk].phb if kk == k else H.levels[kk].phs).to_numpy().astype(np.float64)
            a1, p1 = cicg(F, gm[kk][0], gm[kk][1], probe); a += a1; ph += p1
        kchk.append(np.linalg.norm(ak - a) / max(np.linalg.norm(a), 1e-300))
        return ak, ph
    a = cic(l.acc.to_numpy().astype(np.float64), lo, dx, probe)
    ph = cic(l.phi.to_numpy().astype(np.float64), lo, dx, probe)
    return a, ph


def box_point(k):
    """random point whose leaf level is k"""
    lo, dx = gm[k]
    for _ in range(1000):
        x = lo + rng.random(3) * N * dx
        if leaf(x) == k:
            return x
    return None


rows = []
t0 = time.time()
bins = [(1, 2), (2, 4), (4, 8)]
for k in range(max(1, nl - 6), nl - 1):          # level pairs near the core
    for kind in ('same k+1', 'across k|k+1'):
        for r0, r1 in bins:
            got = 0; tries = 0
            while got < NP and tries < 50 * NP:
                tries += 1
                kb = k + 1
                if kind == 'same k+1':
                    B = box_point(kb); dxr = gm[kb][1]
                else:
                    # probe B just inside box k+1 (within r1 coarse cells of a face), source A outside
                    lo, dx = gm[kb]; B = lo + rng.random(3) * N * dx
                    ax = rng.integers(3); side = rng.integers(2)
                    B[ax] = lo[ax] + (N * dx) * side + (1 - 2 * side) * rng.random() * r1 * gm[k][1]
                    if leaf(B) != kb:
                        continue
                    dxr = gm[k][1]
                if B is None:
                    continue
                d = rng.normal(size=3); d /= np.linalg.norm(d)
                A = B + d * dxr * (r0 + (r1 - r0) * rng.random())
                want = kb if kind == 'same k+1' else k
                if leaf(A) != want:
                    continue
                aB, pB = field_at(A, B)          # field of A at B
                aA, pA = field_at(B, A)          # field of B at A
                rv = B - A; r = np.linalg.norm(rv)
                atrue = -G * m0 * rv / r ** 3    # on B from A
                fas = np.linalg.norm(aB + aA) / (0.5 * (np.linalg.norm(aB) + np.linalg.norm(aA)))
                pas = abs(pB - pA) / (0.5 * abs(pB + pA))
                ferr = np.linalg.norm(aB - atrue) / np.linalg.norm(atrue)
                # energy-relevant: the work of a_B along the pair axis vs d(phi)/dr from the
                # two potentials: radial force components of each side
                rows.append((k, kind, r0, fas, pas, ferr, float(np.dot(aB, rv / r)), float(np.dot(aA, -rv / r))))
                got += 1
            print(f"  level {k:2d} {kind:13s} r {r0}-{r1} cells: {got} pairs ({time.time() - t0:.0f} s)", flush=True)

print("\nforce asymmetry |a_AB + a_BA| / mean|a|, potential asymmetry |phi_A(B) - phi_B(A)| / mean|phi|,"
      "\nforce error vs G m / r^2 (no softening; ~large at 1-2 cells), radial forces: mean (a_r(B) - a_r(A)) / mean a_r")
print(" level  pair            r [cells]   n   F asym med  90%    phi asym med  90%     F err med   radial diff")
R = rows
for k in sorted(set(x[0] for x in R)):
    for kind in ('same k+1', 'across k|k+1'):
        for r0, r1 in bins:
            s = [x for x in R if x[0] == k and x[1] == kind and x[2] == r0]
            if not s:
                continue
            fa = np.array([x[3] for x in s]); pa = np.array([x[4] for x in s]); fe = np.array([x[5] for x in s])
            ra = np.array([x[6] for x in s]); rb = np.array([x[7] for x in s])
            print(f"  {k:2d}   {kind:13s}   {r0}-{r1}       {len(s):3d}   {np.median(fa):.2e}  {np.percentile(fa, 90):.2e}   "
                  f"{np.median(pa):.2e}  {np.percentile(pa, 90):.2e}   {np.median(fe):.2e}   "
                  f"{(ra - rb).mean() / np.abs(0.5 * (ra + rb)).mean():+.2e}")
if kchk:
    print(f"\nkernel (gas.ag) vs numpy sum of level fields: median {np.median(kchk):.1e}, max {np.max(kchk):.1e}")
g.x.from_numpy(X); g.m.from_numpy(M)
