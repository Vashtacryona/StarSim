# --rad-sums tree (6 Dec) against the packed solver's original float64-atomic sums, from one
# state (the same radiation step each time).  Test only.
#   python tools/t_radsums.py      env CKPT_RUN (default runs/fhc_100k_keep), CKPT_FILE (default
#   ckpt_00028838.npz there), STARSIM_ARCH (default cuda), RADRTOL run tolerance (default 1e-4),
#   NREP timing repeats (default 2), FUSED=1 (both with --rad-fused)
# Variants: A, A2 original (atomic sums) twice; T, T2 tree sums twice.
# Stage 1 (round-off), tolerance 1e-6 (the Jacobi CG runs into its iteration limit on the same
#   path every time): T must agree with A as closely as A2 does (3x, or 1e-7 in E / 1e-6 in q).
#   T2 vs T is reported only: the tree sums add in a fixed order, but the solve is still not
#   bit-reproducible (float32 atomic adds at the level interfaces in matvec and make_diag;
#   found 6 Dec, 1050: T/T2 differ by q 7.9e-7, like A/A2).
# Stage 2 (accuracy, speed): reference = the multigrid-preconditioned solve at 1e-6 (it
#   converges there).  At the run tolerance every variant's error against it (E: energy-
#   weighted mean relative difference over the thick levels; q: gas->radiation exchange),
#   iterations, solve time.  PASS: T's error no larger than 2x the larger of A's and A2's,
#   or below the tolerance itself.
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
ARCH = _o.environ.get('STARSIM_ARCH', 'cuda')
import json, time, numpy as np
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
FUSED = _o.environ.get('FUSED') == '1'
dts = H.level_timesteps(cfg['cfl'], cfg['ff_frac'])
dt_rad = cfg.get('rad_every', 4) * float(np.nanmin(dts)) * 3.15576e7
saved = ([l.E.to_numpy() for l in H.levels], [l.Td.to_numpy() for l in H.levels],
         [l.tally.to_numpy() for l in H.levels], g.v.to_numpy(), g.e.to_numpy())
saved_H = (float(H.L_out), int(H.k_thick))
NREP = int(_o.environ.get('NREP', '2'))


def restore():
    for l, E, Td, t in zip(H.levels, *saved[:3]):
        l.E.from_numpy(E); l.Td.from_numpy(Td); l.tally.from_numpy(t)
    g.v.from_numpy(saved[3]); g.e.from_numpy(saved[4])
    H.L_out, H.k_thick = saved_H


def solve(var, nrep):
    H.rad_fused = FUSED and var != 'M'
    H.rad_precond = 'mg' if var == 'M' else 'jacobi'
    H.rad_sums = 'tree' if var.startswith('T') else 'atomic'
    ts = []
    for rep in range(nrep + 1):                       # rep 0 compiles (first time) / warms up
        restore(); ti.sync(); t0 = time.perf_counter()
        it = H.radiation(dt_rad); ti.sync(); ts.append(time.perf_counter() - t0)
    tal = sum(l.tally.to_numpy() for l in H.levels) - sum(saved[2])
    return dict(t=min(ts[1:] or ts), it=it, q=float(tal[3]),
                E=[l.E.to_numpy().astype(np.float64) for l in H.levels])


def cmp(A, B):
    """(max rel. diff, energy-weighted mean rel. diff over the thick levels, |dq|/|q|)"""
    k = H.k_thick
    num = den = 0.0; mx = 0.0
    for EA, EB in zip(A['E'][k:], B['E'][k:]):
        m = EA > 1e-6 * EA.max()
        d = np.abs(EB - EA)
        mx = max(mx, float((d[m] / EA[m]).max()) if m.any() else 0.0)
        num += float(d.sum()); den += float(np.abs(EA).sum())
    return mx, num / den, abs(B['q'] - A['q']) / max(abs(A['q']), 1e-300)


def same(A, B):
    return A['q'] == B['q'] and all(np.array_equal(a, b) for a, b in zip(A['E'], B['E']))


print(f"levels {len(H.levels)}, thick {len(H.levels) - H.k_thick}, dt_rad {dt_rad:.3g} s, "
      f"fused {FUSED}", flush=True)
summary = []
_g.Mesh.rtol = 1e-6
print("\n== stage 1: tolerance 1e-6 (round-off)", flush=True)
st = {}
for v in ['A', 'A2', 'T', 'T2']:
    st[v] = solve(v, 0)
    print(f"{v:3s} iterations {st[v]['it']:5d}  solve {1e3 * st[v]['t']:8.1f} ms  q {st[v]['q']:.9e}", flush=True)
ref = cmp(st['A'], st['A2']); d = cmp(st['A'], st['T'])
ok = d[1] <= max(3 * ref[1], 1e-7) and d[2] <= max(3 * ref[2], 1e-6)
msg = (f"stage 1 T vs A: {'PASS' if ok else 'FAIL'}  E mean {d[1]:.1e} q {d[2]:.1e}  (A/A2 scatter: E mean "
       f"{ref[1]:.1e} q {ref[2]:.1e}; iterations {st['T']['it']} vs {st['A']['it']})")
print(msg, flush=True); summary.append(msg)
rep = same(st['T'], st['T2'])
msg = (f"stage 1 T2 vs T (information): {'bit-identical' if rep else 'differ: E mean %.1e q %.1e' % cmp(st['T'], st['T2'])[1:]}"
       f"  (A2 vs A: {'bit-identical' if same(st['A'], st['A2']) else 'differ'})")
print(msg, flush=True); summary.append(msg)
REF = solve('M', 0)
print(f"reference: multigrid at 1e-6, {REF['it']} iterations, q {REF['q']:.9e}", flush=True)
for tol in [float(v) for v in _o.environ.get('RADRTOL', '1e-4').split(',')]:
    _g.Mesh.rtol = tol
    print(f"\n== stage 2: tolerance {tol:g}", flush=True)
    res = {}
    for v in ['A', 'A2', 'T', 'T2']:
        res[v] = r = solve(v, NREP)
        _, e, dq = cmp(REF, r)
        print(f"{v:3s} iterations {r['it']:5d}  solve {1e3 * r['t']:8.1f} ms  ({1e3 * r['t'] / max(r['it'], 1):.3f} ms/it)  "
              f"error vs reference: E mean {e:.2e}  q {dq:.2e}", flush=True)
    eA = max(cmp(REF, res[v])[1] for v in ('A', 'A2')); qA = max(cmp(REF, res[v])[2] for v in ('A', 'A2'))
    _, e, dq = cmp(REF, res['T'])
    eT = max(cmp(REF, res[v])[1] for v in ('T', 'T2')); qT = max(cmp(REF, res[v])[2] for v in ('T', 'T2'))
    ok = (eT <= max(2 * eA, tol)) and (qT <= max(2 * qA, tol))
    tA = min(res['A']['t'], res['A2']['t']); tT = min(res['T']['t'], res['T2']['t'])
    itA = res['A']['it']; itT = res['T']['it']
    msg = (f"stage 2 tol {tol:g} T: {'PASS' if ok else 'FAIL'}  T worst: E {eT:.1e} q {qT:.1e} (A worst: E {eA:.1e} q {qA:.1e}); "
           f"T2 {'bit-identical' if same(res['T'], res['T2']) else 'DIFFERS'}; per iteration "
           f"{1e3 * tA / max(itA, 1):.3f} -> {1e3 * tT / max(itT, 1):.3f} ms; solve {1e3 * tA:.0f} -> {1e3 * tT:.0f} ms "
           f"(iterations {itA} -> {itT})")
    print(msg, flush=True); summary.append(msg)
print("\nSUMMARY")
for m in summary:
    print(m)
