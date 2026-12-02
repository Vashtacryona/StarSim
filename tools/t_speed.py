# Where the wall time goes, and what sets the time step, from a checkpoint.
#   python tools\t_speed.py NBIG      env CKPT_RUN, CKPT_FILE, STARSIM_ARCH=cuda, SPH_NLIST=1
# Prints, per big step: the run's own profile (ms per substep by stage), finer timers on
# the SPH stages and on collisions / particle locals (wrapped here, GPU-synchronised;
# starsim/ is not changed), and before the first step each level's time-step limits:
# cell Courant, free-fall, SPH cfl h / v_sig, and the rung chosen.
# Setup of the kinetic-pressure mode copied from run.py main().
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, sys, time, glob, collections, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim.constants import k_B, m_H, G, AU, yr

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=True)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
H.safe_mode = True                                   # as run.py without --experimental-fast
kr = float(cfg.get('kp_rho', 0) or 0)
if kr > 0:
    H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
    g.kp_lev[None] = 0
    ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
    H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[cfg['kp_method']]; H.kp_ngb = int(cfg.get('kp_ngb', 64))
    H.sph_nlist = _o.environ.get('SPH_NLIST', '0') == '1'      # env SPH_NLIST=1: --sph-nlist on
    print("SPH neighbour list:", H.sph_nlist, flush=True)
H.deposit(); H.gravity()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
sim._locals_ok = True
if H.kp_on:
    H.kp_setup(); H.kp_forces()

T = collections.defaultdict(float); C = collections.defaultdict(int)


def wrap(obj, name, label):
    f = getattr(obj, name)
    def w(*a, **k):
        ti.sync(); t0 = time.perf_counter()
        r = f(*a, **k)
        ti.sync(); T[label] += time.perf_counter() - t0; C[label] += 1
        return r
    setattr(obj, name, w)


if getattr(H, 'sph', None) is not None:
    for nm in ('_mark', '_count', '_scan', '_scatter', '_density', '_state', '_forces', 'level_dt', '_nl_build'):
        wrap(H.sph, nm, 'sph.' + nm)
for nm in ('kp_switch', 'kp_switch_fix', 'pair_by_cell', 'collide_pairs', 'kp_collide', 'split'):
    if hasattr(g, nm):
        wrap(g, nm, 'gas.' + nm)
for k, l in enumerate(H.levels):
    wrap(l, 'particle_locals', 'mesh.particle_locals')
    wrap(l, 'kick_rung', 'mesh.kick_rung')
wrap(H, 'level_timesteps', 'H.level_timesteps')

# --- time-step limits per level
cfl, ff = cfg['cfl'], cfg['ff_frac']
n = g.n[None]; lev = g.lev_leaf.to_numpy()[:n]; m = g.m.to_numpy()[:n]; kpf = g.kp.to_numpy()[:n] > 0.5
dtl = H.sph.level_dt() if getattr(H, 'sph', None) is not None else np.full(64, 1e30)
print(" lev   dx[AU]   n_leaf    n_kp   Courant[yr]  freefall[yr]  SPH[yr]    -> limit")
dts = []
for k, l in enumerate(H.levels):
    rho, Tm, vm = l.leaf_stats(H.robust_dt)
    cs = np.sqrt(5 / 3 * k_B * max(Tm, 10.0) / (2.33 * m_H))
    dc = cfl * l.dx * AU / (vm * 1e5 + cs) / yr if (rho > 0 or vm > 0) else np.inf
    dfr = ff * np.sqrt(3 * np.pi / (32 * G * rho)) / yr if rho > 0 else np.inf
    ds = cfl * float(dtl[k]) / 0.2109495 if dtl[k] < 1e29 else np.inf
    lim = min(dc, dfr, ds); dts.append(lim)
    why = 'Courant' if lim == dc else ('free-fall' if lim == dfr else 'SPH')
    print(f" {k:3d} {l.dx:8.4f} {((lev == k) & (m > 0)).sum():8d} {((lev == k) & kpf).sum():7d}   {dc:10.3e}  {dfr:10.3e}  {ds:10.3e}  {why}"
          f"  (v_max {vm:.2f} km/s, T {Tm:.0f} K)")
dtf, s = H.rungs(dts, int(cfg.get('max_rung', 6)))
print(f"finest step {dtf:.3e} yr; rungs {list(map(int, s))}; big step {dtf * 2**int(s.max()):.3e} yr", flush=True)
print(H.speed_report(), flush=True)
if getattr(H, 'sph', None) is not None:
    sp = H.sph
    print("sph", sp.stats(), flush=True)
    # candidates scanned per relevant particle (27 cells of its search level) vs neighbours found
    rel = sp.rel.to_numpy()[:n] == 1; idx = np.where(rel)[0]
    hh = sp.h.to_numpy()[:n][idx]; sl = sp.slev.to_numpy()[:n][idx]; nb = sp.cnt.to_numpy()[:n][idx]
    xx = g.x.to_numpy()[:n][idx].astype(np.float64)
    lo = sp.lo.to_numpy(); dxs = sp.dx.to_numpy(); N = sp.N; counts = sp.counts.to_numpy()
    cand = np.zeros(len(idx))
    for o in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T:
        c = np.floor((xx - lo[sl]) / dxs[sl][:, None]).astype(np.int64) + o
        okc = (c.min(1) >= 0) & (c.max(1) < N)
        f = ((sl * N + c[:, 0]) * N + c[:, 1]) * N + c[:, 2]
        cand[okc] += counts[f[okc]]
    print(f"relevant particles {len(idx)}: candidates scanned per particle median {np.median(cand):.0f}, "
          f"mean {cand.mean():.0f}, 90% {np.percentile(cand, 90):.0f}; neighbours found median {np.median(nb):.0f}; "
          f"total pair checks per pass {cand.sum():.3e}", flush=True)
    print(" search level: n particles, median 2h/cell, median candidates")
    for L in np.unique(sl):
        w = sl == L
        print(f"   {L:3d}: {w.sum():7d}  {np.median(2 * hh[w] / dxs[L]):.2f}  {np.median(cand[w]):.0f}", flush=True)
    fl = 2 * hh / dxs[np.maximum(sl + 1, 0).clip(max=len(H.levels) - 1)]
    print(f" particles whose 2h exceeds the next finer cell by < 30% (just missed it): "
          f"{((sl < len(H.levels) - 1) & (fl > 1) & (fl < 1.3)).sum()}", flush=True)

_report = sim.prof.report                    # advance() prints and resets it every 50 substeps:
sim.prof.report = lambda reset=True: ""      # keep the totals for the whole big step instead
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2):
    T.clear(); C.clear(); s0 = sim.step; t0 = time.time()
    dt = sim.advance()
    ns = sim.step - s0; wall = time.time() - t0
    print(f"\nbig {i}: dt={dt:.4f} yr, {ns} substeps, wall {wall:.0f} s = {wall / ns * 1e3:.0f} ms/substep, "
          f"{dt / wall * 3600:.1f} yr per hour", flush=True)
    print(_report(), flush=True)
    for k_, v in sorted(T.items(), key=lambda kv: -kv[1]):
        print(f"   {k_:24s} {v / ns * 1e3:8.1f} ms/substep  ({C[k_] / ns:.1f} calls/substep)", flush=True)
    if getattr(H, 'sph', None) is not None and H.sph.nl_stats() is not None:
        print("   last list statistics:", H.sph.nl_stats(), flush=True)
