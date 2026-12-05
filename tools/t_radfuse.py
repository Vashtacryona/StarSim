# Packed radiation solver options (5 Dec): --rad-fused and --rad-precond mg against the
# packed solver as it was, from one state (the same radiation step each time).
#   J, J2  the original packed solver (Jacobi preconditioner, 4 kernels per iteration), twice
#   F      fused CG (2 kernels per iteration);  M  multigrid preconditioner;  FM  both
# Stage 1 (round-off): at tolerance 1e-6 the Jacobi solver runs into its iteration limit
#   on the same path every time, so F must agree with J as closely as J2 does (3x), and FM
#   with M likewise (M2 = M again).
# Stage 2 (accuracy, speed): reference = M at 1e-6 (converges there; J does not).  At the
#   run tolerance(s) every variant's error against the reference (E: energy-weighted mean
#   relative difference over the thick levels; q: gas->radiation exchange), its iterations
#   and solve time (best of NREP after a warm-up).  PASS: error no larger than 2x the larger
#   of J's and J2's errors, or below the tolerance itself.
#   env CKPT_RUN (default runs/fhc_100k_keep), CKPT_FILE (default ckpt_00028838.npz there),
#       STARSIM_ARCH=cuda, RADRTOL run tolerance list (default 1e-4), MG="sweeps,coarse,omega"
#       (default 1,8,0.8), STAGE1=0 skip stage 1, VARIANTS stage-2 list (default J,J2,F,M,FM),
#       NREP (default 2)
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, time, glob, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim import grid as _g

run = _o.environ.get('CKPT_RUN', 'runs/fhc_100k_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
ck = _o.environ.get('CKPT_FILE') or _o.path.join(run, 'ckpt_00028838.npz')
print("checkpoint", ck, "| arch", ARCH, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
H.deposit()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
H.deposit()
H.fast_radiation = True
dts = H.level_timesteps(cfg['cfl'], cfg['ff_frac'])
dt_rad = cfg.get('rad_every', 4) * float(np.nanmin(dts)) * 3.15576e7
saved = ([l.E.to_numpy() for l in H.levels], [l.Td.to_numpy() for l in H.levels],
         [l.tally.to_numpy() for l in H.levels], g.v.to_numpy(), g.e.to_numpy())
saved_H = (float(H.L_out), int(H.k_thick))
MG = tuple(float(v) for v in _o.environ.get('MG', '1,8,0.8').split(','))
MG = (int(MG[0]), int(MG[1]), MG[2])
NREP = int(_o.environ.get('NREP', '2'))
VARS = _o.environ.get('VARIANTS', 'J,J2,F,M,FM').split(',')


def restore():
    for l, E, Td, t in zip(H.levels, *saved[:3]):
        l.E.from_numpy(E); l.Td.from_numpy(Td); l.tally.from_numpy(t)
    g.v.from_numpy(saved[3]); g.e.from_numpy(saved[4])
    H.L_out, H.k_thick = saved_H


def solve(var):
    H.rad_fused = 'F' in var
    H.rad_precond = 'mg' if 'M' in var else 'jacobi'
    H.rad_mg = MG
    ts = []
    for rep in range(NREP + 1):                       # rep 0 compiles (first time) / warms up
        restore(); ti.sync(); t0 = time.perf_counter()
        it = H.radiation(dt_rad); ti.sync(); ts.append(time.perf_counter() - t0)
    tal = sum(l.tally.to_numpy() for l in H.levels) - sum(saved[2])
    return dict(t=min(ts[1:] or ts), it=it, q=tal[3], esc=tal[2],
                E=[l.E.to_numpy().astype(np.float64) for l in H.levels])


def cmp(A, B):
    k = H.k_thick
    num = den = 0.0; mx = 0.0
    for EA, EB in zip(A['E'][k:], B['E'][k:]):
        m = EA > 1e-6 * EA.max()
        d = np.abs(EB - EA)
        mx = max(mx, float((d[m] / EA[m]).max()) if m.any() else 0.0)
        num += float(d.sum()); den += float(np.abs(EA).sum())
    return mx, num / den, abs(B['q'] - A['q']) / max(abs(A['q']), 1e-300)


def err(R, B):
    """B against the reference R: (E mean relative error, |dq|/q)"""
    mx, mean, dq = cmp(R, B)
    return mean, dq


def setv(var):
    return var.rstrip('2')


nthick = len(H.levels) - H.k_thick
print(f"levels {len(H.levels)}, thick {nthick}, dt_rad {dt_rad:.3g} s, MG {MG}", flush=True)
summary = []
T1 = 1e-6
_g.Mesh.rtol = T1
NREP_ = NREP
if _o.environ.get('STAGE1', '1') == '1':
    NREP = 0
    print(f"\n== stage 1: tolerance {T1:g} (round-off)", flush=True)
    st = {}
    for v in ['J', 'J2', 'F', 'M', 'M2', 'FM']:
        st[v] = solve(setv(v))
        print(f"{v:3s} iterations {st[v]['it']:5d}  solve {1e3 * st[v]['t']:8.1f} ms  q {st[v]['q']:.7e}", flush=True)
    for a_, b_, c_ in (('J', 'J2', 'F'), ('M', 'M2', 'FM')):
        ref = cmp(st[a_], st[b_]); d = cmp(st[a_], st[c_])
        ok = d[1] <= max(3 * ref[1], 1e-7) and d[2] <= max(3 * ref[2], 1e-6)
        msg = (f"stage 1 {c_} vs {a_}: {'PASS' if ok else 'FAIL'}  E mean {d[1]:.1e} q {d[2]:.1e}  "
               f"({a_}/{b_} scatter: E mean {ref[1]:.1e} q {ref[2]:.1e}; iterations {st[c_]['it']} vs {st[a_]['it']})")
        print(msg, flush=True); summary.append(msg)
    REF = st['M']
else:
    NREP = 0
    REF = solve('M')
print(f"reference: M at {T1:g}, {REF['it']} iterations, q {REF['q']:.7e}", flush=True)
NREP = NREP_
for tol in [float(v) for v in _o.environ.get('RADRTOL', '1e-4').split(',')]:
    _g.Mesh.rtol = tol
    res = {}
    print(f"\n== stage 2: tolerance {tol:g}", flush=True)
    for v in VARS:
        res[v] = r = solve(setv(v))
        e, dq = err(REF, r)
        print(f"{v:3s} iterations {r['it']:5d}  solve {1e3 * r['t']:8.1f} ms  ({1e3 * r['t'] / max(r['it'], 1):.2f} ms/it)  "
              f"error vs reference: E mean {e:.2e}  q {dq:.2e}", flush=True)
    js = [err(REF, res[v]) for v in ('J', 'J2') if v in res]
    if js:
        eJ = max(x[0] for x in js); qJ = max(x[1] for x in js)
        tJ = min(res[v]['t'] for v in ('J', 'J2') if v in res)
        for v in VARS:
            if v in ('J', 'J2'):
                continue
            e, dq = err(REF, res[v])
            ok = (e <= max(2 * eJ, tol)) and (dq <= max(2 * qJ, tol))
            msg = (f"stage 2 tol {tol:g} {v}: {'PASS' if ok else 'FAIL'}  E {e:.1e} q {dq:.1e} (J worst: E {eJ:.1e} q {qJ:.1e}); "
                   f"speed {tJ / res[v]['t']:.2f}x of the faster J, iterations {res[v]['it']}")
            print(msg, flush=True); summary.append(msg)
print("\nSUMMARY")
for m in summary:
    print(m)
