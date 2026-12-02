# --fast-radiation check, sharper than radbench --compare: the same radiation step from the
# identical state with the default solver TWICE (its own run-to-run scatter: float32 CG with
# GPU atomics) and with the packed solver.  The packed solver is acceptable if it differs
# from the default no more than the default differs from itself.
#   python tools\t_radcmp.py      env CKPT_RUN, CKPT_FILE, STARSIM_ARCH=cuda
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, time, glob, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim.constants import yr

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
H.deposit()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
H.deposit()
dts = H.level_timesteps(cfg['cfl'], cfg['ff_frac'])
dt_rad = cfg.get('rad_every', 4) * float(np.nanmin(dts)) * yr
n = g.n[None]
saved = ([l.E.to_numpy() for l in H.levels], [l.Td.to_numpy() for l in H.levels],
         [l.tally.to_numpy() for l in H.levels], g.v.to_numpy(), g.e.to_numpy())
# H.L_out (luminosity that escaped in the previous solve) sets the thin levels' field, the
# top thick level's boundary condition; H.k_thick which levels are thick.  Both carry over
# from solve to solve.  RESTORE_LOUT=0: do not restore them (the old, history-dependent test)
saved_H = (float(H.L_out), int(H.k_thick))
RESTORE_LOUT = _o.environ.get('RESTORE_LOUT', '1') == '1'


def restore():
    for l, E, Td, t in zip(H.levels, *saved[:3]):
        l.E.from_numpy(E); l.Td.from_numpy(Td); l.tally.from_numpy(t)
    g.v.from_numpy(saved[3]); g.e.from_numpy(saved[4])
    if RESTORE_LOUT:
        H.L_out, H.k_thick = saved_H


def solve(fast):
    H.fast_radiation = fast
    restore(); ti.sync(); t0 = time.perf_counter()
    it = H.radiation(dt_rad); ti.sync(); t = time.perf_counter() - t0
    tal = sum(l.tally.to_numpy() for l in H.levels) - sum(saved[2])
    v = g.v.to_numpy()[:n].astype(np.float64); v0 = saved[3][:n].astype(np.float64)
    m = g.m.to_numpy()[:n].astype(np.float64)
    dK = 0.5 * (m * ((v ** 2).sum(1) - (v0 ** 2).sum(1))).sum()        # gas heating as kinetic energy
    return dict(t=t, it=it, E=[l.E.to_numpy().astype(np.float64) for l in H.levels], q=tal[3], esc=tal[2],
                v=v, dK=dK)


for fast in (False, True):                       # compile both
    solve(fast)
A = solve(False); A2 = solve(False); B = solve(True)
print(f"radiation step {dt_rad / yr:.3g} yr; times: default {A['t']*1e3:.0f} / {A2['t']*1e3:.0f} ms, "
      f"packed {B['t']*1e3:.0f} ms; CG iterations {A['it']} / {A2['it']} / {B['it']}", flush=True)
for k in ('q', 'esc', 'dK'):
    print(f"  {k:4s}: default {A[k]:+.6e}  default again {A2[k]:+.6e}  packed {B[k]:+.6e}   "
          f"|A2-A|/|A| {abs(A2[k]-A[k])/max(abs(A[k]),1e-300):.1e}   |B-A|/|A| {abs(B[k]-A[k])/max(abs(A[k]),1e-300):.1e}",
          flush=True)


def fielddiff(X, Y):
    """over uncovered cells of the thick levels: max and energy-weighted relative difference,
    and the E (relative to the level's max) of the cell with the largest relative difference"""
    out = []
    for j in range(H.k_thick, len(H.levels)):
        unc = H.levels[j].covered.to_numpy() == 0
        a = X['E'][j][unc]; b = Y['E'][j][unc]
        rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-30)
        k = int(np.argmax(rel))
        wmean = (np.abs(a - b).sum() / max(np.abs(a).sum(), 1e-300))
        out.append((j, rel.max(), wmean, a[k] / max(a.max(), 1e-300), np.percentile(rel, 99)))
    return out


print(" level   max rel diff (A2-A | B-A)   99th pct (A2-A | B-A)   E-weighted (A2-A | B-A)   "
      "E/Emax at worst cell (B-A)")
for (j, m1, w1, e1, p1), (_, m2, w2, e2, p2) in zip(fielddiff(A2, A), fielddiff(B, A)):
    print(f"  {j:3d}    {m1:.1e} | {m2:.1e}             {p1:.1e} | {p2:.1e}           {w1:.1e} | {w2:.1e}"
          f"           {e2:.1e}", flush=True)
dv1 = np.abs(A2['v'] - A['v']).max(); dv2 = np.abs(B['v'] - A['v']).max()
print(f"  largest particle velocity difference: default-default {dv1:.1e}, packed-default {dv2:.1e} km/s",
      flush=True)
# hidden state: several packed solves in a row, each from the same restored level state.
# If the packed solver keeps its own copy of anything between calls, later ones drift.
print("consecutive packed solves from the same restored state (gas->radiation, max field diff vs default):")
for r in range(4):
    Br = solve(True)
    mx = max(m for (_, m, _, _, _) in fielddiff(Br, A))
    print(f"   packed #{r + 2}: q {Br['q']:+.6e} (|B-A|/|A| {abs(Br['q']-A['q'])/abs(A['q']):.1e}), "
          f"max field diff {mx:.1e}", flush=True)
A3 = solve(False)
print(f"   default after them: q {A3['q']:+.6e} (|A3-A|/|A| {abs(A3['q']-A['q'])/abs(A['q']):.1e})", flush=True)

# convergence: are both within the solver tolerance of the true solution?  Reference = the
# default solver converged to rtol 1e-6; then both solvers at the run's tolerance and tighter.
from starsim import grid as _g
rt0 = _g.Mesh.rtol
_g.Mesh.rtol = 1e-6
Ref = solve(False)
print(f"reference (default, rtol 1e-6): q {Ref['q']:+.6e}, {Ref['it']} iterations", flush=True)
for rt in (rt0, 1e-4, 1e-5):
    _g.Mesh.rtol = rt
    for name, fast in (("default", False), ("packed", True)):
        X = solve(fast)
        mx = max(m for (_, m, _, _, _) in fielddiff(X, Ref))
        print(f"   rtol {rt:.0e} {name:7s}: q {X['q']:+.6e} (vs reference {abs(X['q']-Ref['q'])/abs(Ref['q']):.1e}), "
              f"max field diff {mx:.1e}, {X['it']} it, {X['t']*1e3:.0f} ms", flush=True)
_g.Mesh.rtol = rt0
