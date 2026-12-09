# --rad-atol (8 Dec): a looser stopping test near the energy floor - iterations saved and what it does
# to the radiation field, the exchange with the gas and the particles' energies.  Test only.
#   python tools/t_radatol.py      env CKPT_RUN (default runs/fhc_100k_keep), CKPT_FILE (default
#   ckpt_00028838.npz there), STARSIM_ARCH (default cuda), RADRTOL (default 1e-4),
#   ATOLS (default 1e-3,1e-2,1e-1,1: absolute tolerances in units of the floor, a 10 K field),
#   POLY=1: also --rad-precond poly (8 Dec): P (original stop), P2 (again: bit-identical expected),
#   P<c> for each c in POLYC (default 1.2: s(l) = 2 - l/c), PA (poly with --rad-atol PATOL, default 1e-2),
#   JA (Jacobi with --rad-atol PATOL); verdicts for these as for the atol variants.
# One radiation step (3 CG passes) from one state, packed solver with the recommended flags
# (--rad-cg64 on --rad-sums tree --rad-lean on).  O: the original test (atol = rtol); A<x>: --rad-atol x;
# O2: the original again (scatter between two identical solves: bit-identical expected).
# Reference: rtol 1e-7 (original floor treatment).  Against it, per variant:
#   E   energy-weighted mean |E - E_ref| / E_ref over the thick levels; max rel. error where
#       E_ref >= 1e-6 of the largest;
#   cold  cells with E_ref < 100 E_floor: largest |E - E_ref| / E_floor and largest radiation-temperature
#       error |(E / E_ref)^(1/4) - 1|;
#   q   |dq| / |q| (gas -> radiation exchange of the step);
#   gas particle energy change of the step: sum |de - de_ref| / sum |de_ref|, and the largest
#       |de - de_ref| / e (relative to the particle's own energy);
#   (dust temperatures are not set by the radiation step, so not compared)
# Verdicts: "strict" - E, E max, q, gas sum, gas max each at most 2x the original's or below 1e-5 (gas max 1e-6);
# "vs R" - each no worse than R (the original at rtol 10x, i.e. 1e-3: inside the noise in the first-core run
# A/B, borderline in the second core).  Cold-cell measures reach the gas through q and the particle energies.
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
TOL = float(_o.environ.get('RADRTOL', '1e-4'))
ATOLS = [float(v) for v in _o.environ.get('ATOLS', '1e-3,1e-2,1e-1,1').split(',')]
print("checkpoint", ck, "| arch", ARCH, "| tolerance", TOL, "| atol", ATOLS, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
H.deposit()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
H.deposit()
H.fast_radiation = True
H.rad_fused = False; H.rad_precond = 'jacobi'; H.rad_sums = 'tree'; H.rad_cg64 = True; H.rad_lean = True
dts = H.level_timesteps(cfg['cfl'], cfg['ff_frac'])
dt_rad = cfg.get('rad_every', 4) * float(np.nanmin(dts)) * 3.15576e7
saved = ([l.E.to_numpy() for l in H.levels], [l.Td.to_numpy() for l in H.levels],
         [l.tally.to_numpy() for l in H.levels], g.v.to_numpy(), g.e.to_numpy())
saved_H = (float(H.L_out), int(H.k_thick))
n = int(g.n[None])
e0 = saved[4][:n].astype(np.float64)


def restore():
    for l, E, Td, t in zip(H.levels, *saved[:3]):
        l.E.from_numpy(E); l.Td.from_numpy(Td); l.tally.from_numpy(t)
    g.v.from_numpy(saved[3]); g.e.from_numpy(saved[4])
    H.L_out, H.k_thick = saved_H


def solve(rtol, atol, precond='jacobi', c=1.0):
    H.rad_atol = atol
    H.rad_precond = precond; H.rad_poly_c = c
    _g.Mesh.rtol = rtol
    restore(); ti.sync(); t0 = time.perf_counter()
    it = H.radiation(dt_rad); ti.sync(); t = time.perf_counter() - t0
    tal = sum(l.tally.to_numpy() for l in H.levels) - sum(saved[2])
    k = int(H.k_thick)
    return dict(it=it, t=t, q=float(tal[3]), k=k,
                E=[l.E.to_numpy().astype(np.float64) for l in H.levels],
                cov=[l.covered.to_numpy() == 0 for l in H.levels],
                de=g.e.to_numpy()[:n].astype(np.float64) - e0)


solve(TOL, None)                                     # compile / build the packed solver
Ef = H.levels[H.k_thick].Efloor()
print(f"levels {len(H.levels)}, thick {len(H.levels) - H.k_thick}, dt_rad {dt_rad:.3g} s, E_floor {Ef:.3e}", flush=True)
REF = solve(1e-7, None)
print(f"reference: rtol 1e-7, {REF['it']} iterations", flush=True)


def measures(V):
    k = REF['k']
    num = den = 0.0; emax = 0.0; cE = 0.0; cT = 0.0
    Emax = max(float(np.abs(E[c]).max()) for E, c in zip(REF['E'][k:], REF['cov'][k:]) if c.any())
    for ER, EV, c in zip(REF['E'][k:], V['E'][k:], REF['cov'][k:]):
        if not c.any():
            continue
        d = np.abs(EV - ER)[c]; er = np.abs(ER[c])
        num += float(d.sum()); den += float(er.sum())
        big = er >= 1e-6 * Emax
        if big.any():
            emax = max(emax, float((d[big] / er[big]).max()))
        cold = er < 100 * Ef
        if cold.any():
            cE = max(cE, float(d[cold].max() / Ef))
            cT = max(cT, float(np.abs((np.maximum(EV[c][cold], 1e-300) / np.maximum(ER[c][cold], 1e-300)) ** 0.25 - 1).max()))
    dde = np.abs(V['de'] - REF['de'])
    return dict(E=num / den, Emax=emax, cE=cE, cT=cT, q=abs(V['q'] - REF['q']) / max(abs(REF['q']), 1e-300),
                gsum=float(dde.sum() / max(np.abs(REF['de']).sum(), 1e-300)),
                gmax=float((dde / np.maximum(np.abs(e0), 1e-300)).max()))


res = {}
VARS = [('O', None, TOL, 'jacobi', 1.0), ('O2', None, TOL, 'jacobi', 1.0), ('R', None, 10 * TOL, 'jacobi', 1.0)]
VARS += [(f'A{a:g}', a, TOL, 'jacobi', 1.0) for a in ATOLS]
POLY = _o.environ.get('POLY') == '1'
PATOL = float(_o.environ.get('PATOL', '1e-2'))
if POLY:
    VARS += [('P', None, TOL, 'poly', 1.0), ('P2', None, TOL, 'poly', 1.0)]
    VARS += [(f'P{c:g}', None, TOL, 'poly', c) for c in (float(v) for v in _o.environ.get('POLYC', '1.2').split(','))]
    VARS += [('PA', PATOL, TOL, 'poly', 1.0), ('JA', PATOL, TOL, 'jacobi', 1.0)]
for name, atol, rt, pc, cc in VARS:
    V = solve(rt, atol, pc, cc)
    m = measures(V); m.update(it=V['it'], t=V['t']); res[name] = m
    print(f"{name:6s} iterations {V['it']:4d}  {1e3 * V['t']:6.0f} ms | E {m['E']:.1e} max {m['Emax']:.1e} | cold: "
          f"dE/Ef {m['cE']:.1e} dT_rad {m['cT']:.1e} | q {m['q']:.1e} | gas: sum {m['gsum']:.1e} max de/e {m['gmax']:.1e}",
          flush=True)

O = res['O']; R = res['R']
KEYS = ('E', 'Emax', 'q', 'gsum', 'gmax')
print("\nSUMMARY")
if POLY:
    print(f"P2 vs P: {'same' if res['P2']['it'] == res['P']['it'] and res['P2']['q'] == res['P']['q'] else 'DIFFERS'}")
print(f"original: {O['it']} iterations; O2 {'same' if res['O2']['it'] == O['it'] and res['O2']['q'] == O['q'] else 'DIFFERS'}")
print(f"R (rtol {10 * TOL:g}): {R['it']} iterations ({R['it'] / max(O['it'], 1):.2f}x), E {R['E']:.1e} max {R['Emax']:.1e}, "
      f"q {R['q']:.1e}, gas max de/e {R['gmax']:.1e}, cold dT_rad {R['cT']:.1e}")
for nm in [f'A{a:g}' for a in ATOLS] + [v[0] for v in VARS[3 + len(ATOLS):]]:
    m = res[nm]
    ok = all(m[k] <= max(2 * O[k], 1e-6 if k == 'gmax' else 1e-5) for k in KEYS)
    okR = all(m[k] <= R[k] for k in KEYS)
    print(f"{nm}: strict {'PASS' if ok else 'FAIL'}, vs R {'PASS' if okR else 'FAIL'}  iterations {O['it']} -> {m['it']} "
          f"({m['it'] / max(O['it'], 1):.2f}x), time {O['t']:.2f} -> {m['t']:.2f} s; E {m['E']:.1e} (orig {O['E']:.1e}), "
          f"E max {m['Emax']:.1e} ({O['Emax']:.1e}), q {m['q']:.1e} ({O['q']:.1e}), gas max de/e {m['gmax']:.1e} "
          f"({O['gmax']:.1e}), cold dT_rad {m['cT']:.1e} ({O['cT']:.1e})")
