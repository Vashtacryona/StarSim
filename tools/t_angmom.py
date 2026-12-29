# Angular-momentum ledger (14 Dec): which stage of advance() changes the cloud's total Lz?
#   python tools/t_angmom.py NBIG      env CFG (a run's config.json), BETA (rotation, default 0.5 for a clear signal),
#   STARSIM_ARCH, CKPT (start from a checkpoint instead of the cloud),
#   COLLAM=1 (--coll-angmom on), PAIRFIX=1 (--pair-fix on)
# Lz = sum m (x vy - y vx) of all particles, read before and after every call of each stage.
# PASS if |change of Lz| per 10,000 yr is below 0.1% (a collapse takes ~130,000 yr).
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from starsim.run import Simulation
NBIG = int(sys.argv[1]) if len(sys.argv) > 1 else 40
cfg = json.load(open(os.environ.get('CFG', 'runs/rot005_100k_bal_off/config.json')))
cfg.update(arch=os.environ.get('STARSIM_ARCH', 'cpu'), profile=False)
cfg['preset_args'] = dict(cfg['preset_args'], beta=float(os.environ.get('BETA', '0.5')))
cfg.update(coll_angmom=os.environ.get('COLLAM') == '1', pair_fix=os.environ.get('PAIRFIX') == '1')
ck = os.environ.get('CKPT')
sim = Simulation(cfg, state=dict(np.load(ck)) if ck else None); H = sim.H; g = sim.gas
def L():
    n = g.n[None]; x = g.x.to_numpy()[:n].astype(float); v = g.v.to_numpy()[:n].astype(float); m = g.m.to_numpy()[:n].astype(float)
    return np.array([(m * (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0])).sum(), (m * v[:, 1]).sum(), m.sum()])
led = {}
def wrap(obj, name, label):
    f = getattr(obj, name)
    def w(*a, **k):
        a0 = L(); r = f(*a, **k); led[label] = led.get(label, 0) + (L() - a0); return r
    setattr(obj, name, w)
wrap(H, 'kick_rungs', 'gravity + pressure kicks'); wrap(H, 'collide_levels', 'collisions')
wrap(H, 'thermal_levels', 'heating/cooling'); wrap(H, 'radiation', 'radiation'); wrap(sim, '_split', 'splitting')
wrap(H.root, 'drift', 'drift'); wrap(H.root, 'drift_c', 'drift')
L0 = L(); t0 = sim.t
print(f"beta {cfg['preset_args']['beta']}, {g.n[None]} particles, {len(H.levels)} levels, Lz {L0[0]:.4f} M_sun AU km/s", flush=True)
for b in range(NBIG):
    sim.advance()
    if (b + 1) % max(NBIG // 4, 1) == 0:
        c = L(); dt = sim.t - t0
        print(f"t +{dt:.0f} yr: Lz {100 * (c[0] / L0[0] - 1):+.3f}% ({100 * (c[0] / L0[0] - 1) * 1e4 / dt:+.3f}% per 10,000 yr), mass {c[2]:.5f}", flush=True)
for k, v in sorted(led.items(), key=lambda q: -abs(q[1][0])):
    print(f"  {k:26s} dLz {100 * v[0] / L0[0]:+.4f}%   dPy {v[1]:+.1e}")
g.pair_by_cell(len(H.levels) * H.M ** 3); cn = g.counts.to_numpy()[:len(H.levels) * H.M ** 3]; cn = cn[cn > 0]
print('collision cells: share of particles in cells of 1, 2-4, 5-7, >= 8:', ' '.join(f'{100 * cn[(cn >= a) & (cn <= b)].sum() / cn.sum():.0f}%' for a, b in ((1, 1), (2, 4), (5, 7), (8, 1 << 30))))
rate = 100 * (L()[0] / L0[0] - 1) * 1e4 / (sim.t - t0)
print(f"{'PASS' if abs(rate) < 0.1 else 'FAIL'}  Lz conserved: {rate:+.3f}% per 10,000 yr")
