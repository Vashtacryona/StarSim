# Gravity at refinement-level boundaries, from a checkpoint (no time stepping, no hydro).
#  A. net force sum m a over all particles (zero for reciprocal forces), per leaf level,
#     with the control "root level only"
#  B. mesh force vs direct summation (Plummer softening = the particle's leaf cell size)
#     binned by distance to the edge of its own box and to the nearest finer box;
#     and the force jump a particle meets when it crosses into a finer box
#     (child-level vs parent-level force at the same point).
#     B2: shell-averaged inward force, mesh vs direct sum with small softening (EPSR leaf
#     cells), in radial bins around the core centre [cells of the finest level]
#  C. energy consistency: particles moved along straight lines x0 + v t (others fixed)
#     in K small steps; the work of the mesh force (trapezoid, f64) is compared with the
#     change of the measured Egrav (H.potential_energy, as in Etot).  Mismatch per year
#     for: all particles, those that stay on one leaf level, those that cross a level
#     boundary; three step sizes (a step-size error falls ~dt^2, a per-crossing error not).
#     Control: the same with the root level only.
#   env CKPT_RUN, CKPT_FILE, STARSIM_ARCH=cuda, NT (targets per bin, 200), T (path yr, 0.4),
#       PARTS (C, D; default CD), GRAV_SPLIT=1 (--grav-split particle), GRAV_LEVELS=sum,
#       GRAV_STENCIL=4 (--grav-stencil 4), NADD (add this many levels around the core before
#       measuring: resolution test of B2), EPSR (softening of the B2 direct sum in leaf cells, 0.1),
#       FORCE=grad: prototype force = exact gradient of the booked energy term on the particle's
#       leaf level, -grad(phi_CIC) + m grad(phi_self)/2, computed here in numpy from l.phi (the
#       code's force is the centred difference of phi, CIC-interpolated)
#   python tools\t_gravb.py
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, glob, time, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim.grid import AU_YR_PER_KMS, CodeUnits
from starsim.constants import M_sun, AU, yr

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
if _o.environ.get('GRAV_LEVELS', 'nested') != 'nested':  # env GRAV_LEVELS=sum / sum-gradient
    cfg['grav_levels'] = _o.environ['GRAV_LEVELS']
cfg['grav_stencil'] = int(_o.environ.get('GRAV_STENCIL', cfg.get('grav_stencil', 2) or 2))   # env GRAV_STENCIL=4
print('gravity difference stencil order:', cfg['grav_stencil'], flush=True)
ck =_o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
for _i in range(int(_o.environ.get('NADD', '0'))):        # env NADD: extra refinement levels on the core
    H.deposit(stats=False); H.add_level()
    print(f"added level {len(H.levels) - 1}: cell {float(H.levels[-1].dx):.4g} AU", flush=True)
H.grav_split = _o.environ.get('GRAV_SPLIT', '0') == '1'      # env GRAV_SPLIT=1: --grav-split particle
print('gravity split by particle:', H.grav_split, ' levels summed:', H.grav_sum, flush=True)
G = float(CodeUnits.G); EU = M_sun * (AU / yr) ** 2          # code energy unit -> erg
n = g.n[None]; N = H.N
X0 = g.x.to_numpy(); st = g.get_state(); m = st['m'].astype(np.float64); v = st['v'].astype(np.float64)
x0 = st['x'].astype(np.float64); alive = m > 0


def geom():
    return [(l.lo_f.to_numpy().astype(np.float64), float(l.dx)) for l in H.levels]


def leaf_of(x, gm):
    lv = np.zeros(len(x), np.int32)
    for k, (lo, dx) in enumerate(gm):
        c = np.floor((x - lo) / dx); ins = np.all((c >= 0) & (c < N), axis=1)
        lv[ins] = k
    return lv


def cic(F, lo, dx, x):
    u = (x - lo) / dx - 0.5; b = np.floor(u).astype(np.int64); fr = u - b
    a = np.zeros((len(x), 3))
    for o in np.ndindex(2, 2, 2):
        c = np.clip(b + np.array(o), 0, N - 1)
        w = np.prod(np.where(np.array(o) == 1, fr, 1 - fr), axis=1)
        a += w[:, None] * F[c[:, 0], c[:, 1], c[:, 2]]
    return a


FORCE = _o.environ.get('FORCE', 'cd')
print('force:', FORCE, flush=True)
_ODIFF = {}
for _o1 in np.ndindex(2, 2, 2):
    for _o2 in np.ndindex(2, 2, 2):
        _r = np.linalg.norm(np.subtract(_o1, _o2)); _ODIFF[(_o1, _o2)] = -G / (_r if _r > 0 else 0.5)


def cic_grad(phi, lo, dx, x, mm):
    """-d/dx of [phi_CIC(x) - mm phi_self(x)/2]: the exact force of the booked energy term"""
    u = (x - lo) / dx - 0.5; b = np.floor(u).astype(np.int64); fr = u - b
    W = {}; dW = {}
    for o in np.ndindex(2, 2, 2):
        oa = np.array(o); f1 = np.where(oa == 1, fr, 1 - fr); s1 = np.where(oa == 1, 1.0, -1.0) / dx
        W[o] = np.prod(f1, axis=1)
        dW[o] = np.stack([s1[k] * np.prod(np.delete(f1, k, axis=1), axis=1) for k in range(3)], axis=1)
    a = np.zeros((len(x), 3))
    for o in np.ndindex(2, 2, 2):
        c = np.clip(b + np.array(o), 0, N - 1)
        ws = sum(W[o2] * _ODIFF[(o, o2)] for o2 in np.ndindex(2, 2, 2)) / dx     # sum_o' w_o' g(o-o')
        a += -dW[o] * phi[c[:, 0], c[:, 1], c[:, 2]][:, None] + dW[o] * (mm * ws)[:, None]
    return a


def solve():
    """deposit + full gravity; per-particle leaf-level acceleration [AU/yr^2], Egrav [erg]"""
    H.deposit(stats=False); H.gravity()
    xs = g.x.to_numpy()[:n].astype(np.float64); lv = g.lev_leaf.to_numpy()[:n]
    if H.grav_sum:                              # the kernel's summed acceleration
        H.grav_gather(); a = g.ag.to_numpy()[:n].astype(np.float64); a[~alive] = 0.0
        return a, lv, H.potential_energy(), None
    a = np.zeros((n, 3)); accs = [l.acc.to_numpy().astype(np.float64) for l in H.levels]
    for k, l in enumerate(H.levels):
        s = (lv == k) & alive
        lo = l.lo_f.to_numpy().astype(np.float64)
        if FORCE == 'grad':
            a[s] = cic_grad(l.phi.to_numpy().astype(np.float64), lo, l.dx, xs[s], m[s])
        else:
            a[s] = cic(accs[k], lo, l.dx, xs[s])
    return a, lv, H.potential_energy(), accs


a0, lv0, E0, accs = solve()
gm = geom()
print(f"particles {alive.sum()}, levels {len(H.levels)}, finest dx {gm[-1][1]:.4g} AU, Egrav {E0:.5e} erg", flush=True)

# ---------------------------------------------------------------- A. net force
print("\nA. net force  |sum m a| / sum m |a|   (0 for reciprocal forces)")
ma = m[:, None] * a0
print(f"   all particles: {np.linalg.norm(ma[alive].sum(0)) / np.linalg.norm(ma[alive], axis=1).sum():.2e}")
for k in range(len(H.levels)):
    s = alive & (lv0 == k)
    if s.sum():
        print(f"   leaf level {k:2d} ({s.sum():7d} particles, dx {gm[k][1]:.3g} AU): net force on them / their sum m|a| "
              f"{np.linalg.norm(ma[s].sum(0)) / np.linalg.norm(ma[s], axis=1).sum():.2e}")

# ---------------------------------------------------------------- B. direct summation
x_f = ti.Vector.field(3, ti.f64, n); m_f = ti.field(ti.f64, n)
x_f.from_numpy(x0); m_f.from_numpy(np.where(alive, m, 0.0))
NTMAX = 20000
tx = ti.Vector.field(3, ti.f64, NTMAX); te = ti.field(ti.f64, NTMAX); ta = ti.Vector.field(3, ti.f64, NTMAX)


@ti.kernel
def direct(nt: ti.i32, nsrc: ti.i32, Gc: ti.f64):
    for i in range(nt):                             # one thread per target, sources serial
        a = ti.Vector([0.0, 0.0, 0.0], ti.f64)
        for j in range(nsrc):
            d = x_f[j] - tx[i]; d2 = d.dot(d)
            if m_f[j] > 0 and d2 > 0:
                r2 = d2 + te[i] ** 2
                a += Gc * m_f[j] * d / (r2 * ti.sqrt(r2))
        ta[i] = a


def d_edge(x, k):
    """distance [cells of level k] from x inside box k to its nearest face"""
    lo, dx = gm[k]; u = (x - lo) / dx
    return np.minimum(u, N - u).min(axis=1)


def d_child(x, k):
    """Chebyshev distance [cells of level k] from x outside box k+1 to that box"""
    lo, dx = gm[k + 1]; L = N * dx; u = np.maximum(np.maximum(lo - x, x - (lo + L)), 0)
    return u.max(axis=1) / gm[k][1]


rng = np.random.default_rng(1); NT = int(_o.environ.get('NT', '200'))
bins = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)]
idx = np.nonzero(alive)[0]
de = np.full(n, np.inf); dc = np.full(n, np.inf)
for k in range(len(H.levels)):
    s = idx[lv0[idx] == k]
    if k > 0:
        de[s] = d_edge(x0[s], k)
    if k + 1 < len(H.levels):
        dc[s] = d_child(x0[s], k)
groups = {}
for name, dd in (("inside own box, distance to its edge", de), ("outside a finer box, distance to it", dc)):
    for b in bins:
        s = idx[(dd[idx] >= b[0]) & (dd[idx] < b[1]) & (lv0[idx] >= 4)]     # levels 0-3: far from the core
        if len(s):
            groups[(name, b)] = rng.choice(s, min(NT, len(s)), replace=False)
tg = np.concatenate(list(groups.values())); tg = np.unique(tg)[:NTMAX]
tx.from_numpy(np.pad(x0[tg], ((0, NTMAX - len(tg)), (0, 0))))
eps = np.array([gm[k][1] for k in lv0[tg]])
te.from_numpy(np.pad(eps, (0, NTMAX - len(tg))))
ta.fill(0); t1 = time.time(); direct(len(tg), n, G); ti.sync()
ad = ta.to_numpy()[:len(tg)]; pos = {p: i for i, p in enumerate(tg)}
print(f"\nB. mesh force vs direct sum (Plummer eps = own leaf cell; targets on levels >= 4; {len(tg)} targets, {time.time()-t1:.0f} s)")
print("   group                                   cells     n   median err  90% err   mean radial err")
fin = alive & (lv0 == lv0.max()); cen = np.average(x0[fin], axis=0, weights=m[fin])      # core centre
for (name, b), s in groups.items():
    ii = np.array([pos[p] for p in s if p in pos])
    am = a0[s]; ar = ad[ii]
    err = np.linalg.norm(am - ar, axis=1) / np.linalg.norm(ar, axis=1)
    rh = x0[s] - cen; rh /= np.linalg.norm(rh, axis=1)[:, None] + 1e-30
    rerr = ((am - ar) * rh).sum(1) / np.linalg.norm(ar, axis=1)
    print(f"   {name:38s} {b[0]:3g}-{b[1]:<4g} {len(s):5d}   {np.median(err):.3f}     {np.percentile(err, 90):.3f}    {rerr.mean():+.4f}")

# B2. radial bins around the core centre (shell-averaged inward force, mesh / direct)
EPSR = float(_o.environ.get('EPSR', '0.1'))
dxf = gm[len(H.levels) - 1][1]; rr = np.linalg.norm(x0 - cen, axis=1) / dxf
rgroups = {}
for b in [(0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64)]:
    s = idx[(rr[idx] >= b[0]) & (rr[idx] < b[1])]
    if len(s):
        rgroups[b] = rng.choice(s, min(NT, len(s)), replace=False)
tg2 = np.unique(np.concatenate(list(rgroups.values())))[:NTMAX]
tx.from_numpy(np.pad(x0[tg2], ((0, NTMAX - len(tg2)), (0, 0))))
te.from_numpy(np.pad(EPSR * np.array([gm[k][1] for k in lv0[tg2]]), (0, NTMAX - len(tg2))))
ta.fill(0); t1 = time.time(); direct(len(tg2), n, G); ti.sync()
ad2 = ta.to_numpy()[:len(tg2)]; pos2 = {p: i for i, p in enumerate(tg2)}
print(f"\nB2. radial bins around the core centre: direct sum softened {EPSR:g} leaf cells; finest cell {dxf:.4g} AU ({time.time()-t1:.0f} s)")
print("   r [finest cells]   r [AU]            n    <a_in mesh>/<a_in direct> - 1   median |a - a_d|/|a_d|")
for b, s in rgroups.items():
    ii = np.array([pos2[p] for p in s]); am = a0[s]; ar = ad2[ii]
    rh = x0[s] - cen; rh /= np.linalg.norm(rh, axis=1)[:, None] + 1e-30
    ain_m = -(am * rh).sum(1); ain_d = -(ar * rh).sum(1)
    err = np.linalg.norm(am - ar, axis=1) / np.linalg.norm(ar, axis=1)
    print(f"   {b[0]:3g}-{b[1]:<4g}          {b[0]*dxf:.3f}-{b[1]*dxf:<7.3f}  {len(s):5d}    {ain_m.mean() / ain_d.mean() - 1:+.4f}                          {np.median(err):.4f}")

if accs is not None:
    print("\n   force jump on entering a finer box: |a(child level) - a(parent level)| / |a| at the same point")
    print("   level  depth inside child [child cells]   n    median   90%")
    for k in range(4, len(H.levels)):
        s = idx[lv0[idx] == k]
        if len(s) == 0:
            continue
        dd = d_edge(x0[s], k)
        for b in [(0, 1), (1, 2), (2, 4), (8, 1e9)]:
            ss = s[(dd >= b[0]) & (dd < b[1])]
            if len(ss) < 5:
                continue
            ac = a0[ss]; ap = cic(accs[k - 1], gm[k - 1][0], gm[k - 1][1], x0[ss])
            j = np.linalg.norm(ac - ap, axis=1) / np.linalg.norm(ac, axis=1)
            print(f"   {k:5d}  {b[0]:3g}-{b[1]:<4g}                          {len(ss):6d}  {np.median(j):.3f}  {np.percentile(j, 90):.3f}")

# ---------------------------------------------------------------- C. energy consistency
Tpath = float(_o.environ.get('T', '0.4'))
vv = v * AU_YR_PER_KMS                              # AU/yr
# which particles change leaf level along x0 + v t (sampled finely)
lvs = [leaf_of(x0 + vv * t, gm) for t in np.linspace(0, Tpath, 81)]
cross = alive & np.any(np.array(lvs) != lvs[0], axis=0)
inroot = alive & np.all([np.all(np.abs(x0 + vv * t - (gm[0][0] + N * gm[0][1] / 2)) < N * gm[0][1] / 2 * 0.98, axis=1)
                         for t in (0, Tpath)], axis=0)
print(f"\nC. energy consistency over {Tpath} yr straight paths: particles crossing a level boundary {(cross & inroot).sum()} "
      f"of {inroot.sum()}")


def path(sel, K):
    """move sel along x0 + v t in K steps; return (sum of work [erg], dEgrav [erg])"""
    W = 0.0; a_prev, _, E_start, _ = solve(); dt = Tpath / K; x = x0.copy()
    for i in range(K):
        x_new = x.copy(); x_new[sel] = x0[sel] + vv[sel] * dt * (i + 1)
        X = X0.copy(); X[:n] = x_new; g.x.from_numpy(X.astype(np.float32))
        a_new, _, E_new, _ = solve()
        dxs = x_new[sel] - x[sel]
        W += (0.5 * m[sel, None] * (a_prev[sel] + a_new[sel]) * dxs).sum() * EU
        a_prev = a_new; x = x_new
    g.x.from_numpy(X0); E_end = E_new
    return W, E_end - E_start


PARTS = _o.environ.get('PARTS', 'CD')          # env PARTS: which of C, D to run (A, B always)
if 'C' in PARTS:
    print("   subset              K    dEgrav [erg]   work [erg]    mismatch dEgrav+W   per yr      mismatch/|dEgrav|")
    for name, sel in (("all", inroot), ("stay on one level", inroot & ~cross), ("cross a boundary", inroot & cross)):
        for K in (10, 20, 40):
            t1 = time.time(); W, dE = path(sel, K)
            print(f"   {name:18s} {K:3d}  {dE:+.4e}   {W:+.4e}   {dE + W:+.4e}         {(dE + W) / Tpath:+.2e}   "
                  f"{(dE + W) / max(abs(dE), 1e-30):+.2e}   ({time.time()-t1:.0f} s)", flush=True)
    # control: root level only (no level boundaries)
    lv_all = H.levels; off_all = H.offsets
    H.levels = lv_all[:1]; H.offsets = off_all[:1]; H._phi_np, H._ext = {}, {}
    for K in (10, 40):
        W, dE = path(inroot, K)
        print(f"   control root only   {K:3d}  {dE:+.4e}   {W:+.4e}   {dE + W:+.4e}         {(dE + W) / Tpath:+.2e}   "
              f"{(dE + W) / max(abs(dE), 1e-30):+.2e}", flush=True)
    H.levels = lv_all; H.offsets = off_all; H._phi_np, H._ext = {}, {}
    print("\nobserved Etot drift in the run at this time: about -6e37 erg/yr (log: -1.07e40 erg over 174 yr; t_core, 4 big steps: -6.4e37/yr)")

# ---------------------------------------------------------------- D. where the mismatch comes from
if 'D' in PARTS:
    print("\nD. mismatch dEgrav + W by subset of moving particles (others fixed), K = 10")
    dmin = np.minimum(np.where(np.isfinite(de), de, 1e9), dc)       # cells to the nearest level-box face
    subs = [("stay, leaf 0-3", inroot & ~cross & (lv0 <= 3)),
            ("stay, leaf 4-10", inroot & ~cross & (lv0 >= 4) & (lv0 <= 10)),
            ("stay, leaf 11 (core)", inroot & ~cross & (lv0 == 11)),
            ("stay, < 2 cells from a box face", inroot & ~cross & (dmin < 2)),
            ("stay, >= 2 cells from any face", inroot & ~cross & (dmin >= 2))]
    for name, sel in subs:
        W, dE = path(sel, 10)
        print(f"   {name:34s} n {sel.sum():7d}  dEgrav {dE:+.4e}  W {W:+.4e}  mismatch {dE + W:+.4e} "
              f"({(dE + W) / Tpath:+.2e}/yr, {(dE + W) / max(abs(dE), 1e-30):+.2e} of dEgrav)", flush=True)
    # crossers: levels, and the jump of their own Egrav term 1/2 m (phi - m phi_self) at the crossing point
    solve()                                     # fields of the starting state again
    phis = [l.phi.to_numpy().astype(np.float64) for l in H.levels]

    def eterm(k, x, mm):
        lo, dx = gm[k]; u = (x - lo) / dx - 0.5; b = np.floor(u).astype(np.int64); fr = u - b
        ph = 0.0; ps = 0.0
        for o in np.ndindex(2, 2, 2):
            c = np.clip(b + np.array(o), 0, N - 1); w1 = np.prod(np.where(np.array(o) == 1, fr, 1 - fr))
            ph += w1 * phis[k][c[0], c[1], c[2]]
            for o2 in np.ndindex(2, 2, 2):
                w2 = np.prod(np.where(np.array(o2) == 1, fr, 1 - fr)); r = np.linalg.norm(np.subtract(o, o2))
                ps += w1 * w2 * (-G / ((r if r > 0 else 0.5) * dx))
        return 0.5 * mm * (ph - ps * mm) * EU
    ts = np.linspace(0, Tpath, 81); L_ = np.array(lvs)
    print("   crossers: particle  leaf from -> to   m [M_sun]   own-term jump at crossing [erg]")
    tot = 0.0
    for p in np.nonzero(inroot & cross)[0]:
        i = np.nonzero(L_[:, p] != L_[0, p])[0][0]; xc = x0[p] + vv[p] * ts[i]
        jmp = eterm(L_[i, p], xc, m[p]) - eterm(L_[0, p], xc, m[p]); tot += jmp
        print(f"   {p:9d}  {L_[0, p]:2d} -> {L_[i, p]:2d}   {m[p]:.3e}   {jmp:+.3e}")
    print(f"   sum of own-term jumps {tot:+.4e} erg  (cf. mismatch of the crossers in C: -2.59e37)")
