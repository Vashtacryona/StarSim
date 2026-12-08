# --rad-extrap (8 Dec): does starting the radiation CG from the last two solutions extrapolated
# need fewer iterations than starting from the last one, with the same accuracy?  Test only.
#   python tools/t_radextrap.py [NBIG]   NBIG big steps of the run (default 2)
#   env CKPT_RUN (default runs/fhc_100k_keep), CKPT_FILE (default ckpt_00028838.npz there),
#       STARSIM_ARCH (default cuda), RADRTOL run tolerance (default 1e-4), REFEVERY (default 4:
#       every 4th solve also gets a converged reference), FACTOR extrapolation factor (default 1)
# Set up as a run with the recommended flags (--rad-cg64 on --rad-sums tree --kick-sums tree
# --compensated-drift on --cell-scan tiled --rad-lean on).  The run advances with --rad-extrap on;
# at every radiation step, from the same saved state, the solve is done
#   off: started from E (the original), then
#   on:  started from E + (dt/dt_prev)(E - E_prev) (the run continues from this one),
#   ref (every REFEVERY-th step): off at tolerance 1e-6.
# Paired, so the iteration counts compare the same linear systems.  Check of the restore: the
# first step's off solve is done twice and must be bit-identical.
# PASS: on needs fewer iterations in total, and at every reference its error (energy-weighted mean
# relative difference of E over the thick levels, and of the gas->radiation exchange q) is no
# larger than 2x off's or below the tolerance.
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
ARCH = _o.environ.get('STARSIM_ARCH', 'cuda')
import json, time, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim import grid as _g

NBIG = int(_s.argv[1]) if len(_s.argv) > 1 else 2
run = _o.environ.get('CKPT_RUN', 'runs/fhc_100k_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
ck = _o.environ.get('CKPT_FILE') or _o.path.join(run, 'ckpt_00028838.npz')
TOL = float(_o.environ.get('RADRTOL', '1e-4'))
REFEVERY = int(_o.environ.get('REFEVERY', '4'))
FACTOR = float(_o.environ.get('FACTOR', '1'))
print("checkpoint", ck, "| arch", ARCH, "| tolerance", TOL, "| factor", FACTOR, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas

# as run.py main() with the recommended flags
H.safe_mode = True
_g.Mesh.rtol = TOL
H.fast_radiation = True
H.rad_fused = False; H.rad_precond = 'jacobi'; H.rad_sums = 'tree'; H.rad_cg64 = True; H.rad_lean = True
H.kick_sums = 'tree'; H.compensated_drift = True; g.cell_scan = 'tiled'
kr = float(cfg.get('kp_rho', 0) or 0)
if kr > 0:
    H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
    g.kp_lev[None] = 0
    ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
    meth = cfg.get('kp_method', 'mesh') or 'mesh'
    H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[meth]; H.kp_ngb = int(cfg.get('kp_ngb', 64) or 64)
    H.sph_nlist = bool(cfg.get('sph_nlist', False)) and meth == 'sph'
    H.sph_relax = int(cfg.get('sph_relax', 3))
    sim._locals_ok = False

orig = H.radiation


def snap():
    ps = getattr(H, '_packed', None)
    hs = None
    if ps is not None and ps.hist is not None:
        hs = (ps, ps.hist.to_numpy(), list(ps.hkeys), ps.hdt)
    return ([l.E.to_numpy() for l in H.levels], [l.Td.to_numpy() for l in H.levels],
            [l.tally.to_numpy() for l in H.levels], g.v.to_numpy(), g.e.to_numpy(),
            float(H.L_out), int(H.k_thick), hs)


def restore(s):
    for l, E, Td, t in zip(H.levels, *s[:3]):
        l.E.from_numpy(E); l.Td.from_numpy(Td); l.tally.from_numpy(t)
    g.v.from_numpy(s[3]); g.e.from_numpy(s[4])
    H.L_out, H.k_thick = s[5], s[6]
    hs = s[7]
    if hs is not None and getattr(H, '_packed', None) is hs[0]:
        hs[0].hist.from_numpy(hs[1]); hs[0].hkeys = list(hs[2]); hs[0].hdt = hs[3]


def one(dts, s0, extrap, tol):
    restore(s0)
    H.rad_extrap = extrap
    _g.Mesh.rtol = tol
    ti.sync(); t0 = time.perf_counter()
    it = orig(dts)
    ti.sync(); t = time.perf_counter() - t0
    tal = sum(l.tally.to_numpy() for l in H.levels) - sum(s0[2])
    return dict(it=it, t=t, q=float(tal[3]), E=[l.E.to_numpy().astype(np.float64) for l in H.levels],
                k=int(H.k_thick))


def cmp(A, B):
    """energy-weighted mean relative difference of E over A's thick levels, |dq|/|q|"""
    num = den = 0.0
    for EA, EB in zip(A['E'][A['k']:], B['E'][A['k']:]):
        num += float(np.abs(EB - EA).sum()); den += float(np.abs(EA).sum())
    return num / max(den, 1e-300), abs(B['q'] - A['q']) / max(abs(A['q']), 1e-300)


def same(A, B):
    return A['q'] == B['q'] and all(np.array_equal(a, b) for a, b in zip(A['E'], B['E']))


rows = []
calls = [0]
notes = []


def radiation(dts):
    n = calls[0]; calls[0] += 1
    s0 = snap()
    ref = None
    if n > 0 and n % REFEVERY == 0:
        ref = one(dts, s0, 0.0, 1e-6)
    off = one(dts, s0, 0.0, TOL)
    if n == 0:
        off2 = one(dts, s0, 0.0, TOL)
        ok = same(off, off2)
        notes.append(f"restore check (off twice from the same state): {'bit-identical' if ok else 'DIFFER %.1e %.1e' % cmp(off, off2)}")
        print("  " + notes[-1], flush=True)
    on = one(dts, s0, FACTOR, TOL)                   # the run continues from this one
    ps = H._packed
    gj = ps.hg.to_numpy()[:len(H.levels) - H.k_thick] if ps.hist is not None else np.zeros(1)
    d = cmp(off, on)
    r = dict(n=n, step=sim.step, nthick=len(H.levels) - H.k_thick, gmax=float(gj.max()), gn=int((gj > 0).sum()),
             off=off['it'], on=on['it'], toff=off['t'], ton=on['t'], dE=d[0], dq=d[1])
    line = (f"solve {n:3d} step {sim.step:6d} thick {r['nthick']:2d} extrapolated on {r['gn']:2d} (g {r['gmax']:.2f})  "
            f"iterations off {off['it']:4d} on {on['it']:4d}  time {1e3 * off['t']:6.0f} -> {1e3 * on['t']:6.0f} ms  "
            f"on vs off: E {d[0]:.1e} q {d[1]:.1e}")
    if ref is not None:
        eo = cmp(ref, off); en = cmp(ref, on)
        r.update(eoE=eo[0], eoq=eo[1], enE=en[0], enq=en[1], ref_it=ref['it'])
        line += f"  | ref ({ref['it']} it): error off E {eo[0]:.1e} q {eo[1]:.1e}, on E {en[0]:.1e} q {en[1]:.1e}"
    print(line, flush=True)
    rows.append(r)
    _g.Mesh.rtol = TOL
    H.rad_extrap = FACTOR
    return on['it']


H.radiation = radiation
print(f"levels {len(H.levels)}, particles {g.n[None]}", flush=True)
for i in range(NBIG):
    s0 = sim.step; t0 = time.perf_counter()
    sim.advance()
    print(f"big step {i}: {sim.step - s0} substeps, wall {time.perf_counter() - t0:.0f} s (incl. the paired solves)", flush=True)

R = rows[1:]                                         # the first solve has no history (identical)
off = sum(r['off'] for r in R); on = sum(r['on'] for r in R)
toff = sum(r['toff'] for r in R); ton = sum(r['ton'] for r in R)
refs = [r for r in R if 'eoE' in r]
acc = all((r['enE'] <= max(2 * r['eoE'], TOL)) and (r['enq'] <= max(2 * r['eoq'], TOL)) for r in refs)
ok = on < off and acc
print("\nSUMMARY")
for m in notes:
    print(m)
print(f"{len(R)} solves with history: iterations off {off} on {on} ({on / max(off, 1):.3f}x), "
      f"solve time {toff:.1f} -> {ton:.1f} s ({ton / max(toff, 1e-9):.3f}x)")
if refs:
    print(f"{len(refs)} references: worst error off E {max(r['eoE'] for r in refs):.1e} q {max(r['eoq'] for r in refs):.1e}; "
          f"on E {max(r['enE'] for r in refs):.1e} q {max(r['enq'] for r in refs):.1e}")
print(f"largest on-vs-off difference: E {max(r['dE'] for r in R):.1e} q {max(r['dq'] for r in R):.1e}")
print("RESULT:", "PASS" if ok else "FAIL", "(fewer iterations: %s, accuracy: %s)" % (on < off, acc if refs else "no reference"))
