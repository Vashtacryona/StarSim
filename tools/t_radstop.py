# What decides when the radiation CG stops?  (8 Dec, diagnosis for a different stopping test)
# Test only.  python tools/t_radstop.py
#   env CKPT_RUN (default runs/fhc_100k_keep), CKPT_FILE (default ckpt_00028838.npz there),
#       STARSIM_ARCH (default cuda), RADRTOL run tolerance (default 1e-4)
# One radiation step from a checkpoint, packed solver with the recommended flags (--rad-cg64 on
# --rad-sums tree --rad-lean on).  The step has newton + 1 = 3 CG solves (passes).
# 1. Reference: pass 0 solved to 1e-9 (its linear system depends only on the state).
# 2. At the run tolerance, at every check (8 iterations) of every pass: the stopping measure (largest
#    relative residual of any cell, |r| / (diag max(|x|, Ef))), alternative measures (the same ratio
#    summed with the weights diag max(|x|,Ef), i.e. sum|r| / sum diag max(|x|,Ef); its 99.9th and 99th
#    percentiles), where the worst cell sits (level, x/Ef, x/max), and for pass 0 the true error vs
#    the reference: energy-weighted mean |x - x_ref| / |x_ref| (cell volume s^3) and the largest
#    relative error among cells holding 1e-6 of the largest energy density or more.
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
ARCH = _o.environ.get('STARSIM_ARCH', 'cuda')
import json, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim import grid as _g

run = _o.environ.get('CKPT_RUN', 'runs/fhc_100k_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
ck = _o.environ.get('CKPT_FILE') or _o.path.join(run, 'ckpt_00028838.npz')
TOL = float(_o.environ.get('RADRTOL', '1e-4'))
print("checkpoint", ck, "| arch", ARCH, "| tolerance", TOL, flush=True)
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


def restore():
    for l, E, Td, t in zip(H.levels, *saved[:3]):
        l.E.from_numpy(E); l.Td.from_numpy(Td); l.tally.from_numpy(t)
    g.v.from_numpy(saved[3]); g.e.from_numpy(saved[4])
    H.L_out, H.k_thick = saved_H


# first solve: builds the packed solver
restore(); _g.Mesh.rtol = TOL; it0 = H.radiation(dt_rad)
ps = H._packed
print(f"levels {len(H.levels)}, thick {len(H.levels) - H.k_thick}, dt_rad {dt_rad:.3g} s, "
      f"first solve {it0} iterations", flush=True)
Ef = H.levels[H.k_thick].Efloor()
N = ps.N


def wvol(nl):
    ref = H.levels[H.k_thick].dx_cm
    return np.array([(l.dx_cm / ref) ** 3 for l in H.levels[H.k_thick:]])[:nl, None, None, None]


# 1. reference for pass 0
xref = {}


def grab(npass, it, r, nl):
    if npass == 0:
        xref['x'] = ps.x.to_numpy()[:nl].astype(np.float64); xref['it'] = it
        xref['m'] = ps.mask.to_numpy()[:nl] == 1


restore(); _g.Mesh.rtol = 1e-9; ps.on_check = grab
H.radiation(dt_rad)
print(f"reference pass 0: {xref['it']} iterations to 1e-9", flush=True)
XR = xref['x']; M = xref['m']

# 2. the run tolerance, every check
rows = []


def watch(npass, it, r, nl):
    x = ps.x.to_numpy()[:nl].astype(np.float64); rr = ps.r.to_numpy()[:nl].astype(np.float64)
    dg = ps.diag.to_numpy()[:nl].astype(np.float64); m = ps.mask.to_numpy()[:nl] == 1
    d = dg * np.maximum(np.abs(x), Ef)
    rel = np.where(m, np.abs(rr) / np.maximum(d, 1e-37), 0.0)
    flat = rel[m]
    wsum = float(np.abs(rr[m]).sum() / d[m].sum())
    p999, p99 = (float(np.percentile(flat, q)) for q in (99.9, 99.0))
    k = np.unravel_index(np.argmax(rel), rel.shape)
    row = dict(npass=npass, it=it, r=r, w=wsum, p999=p999, p99=p99, lev=int(k[0]),
               xEf=float(x[k] / Ef), xmax=float(x[k] / np.abs(x[m]).max()),
               nbad=int((flat > TOL).sum()), ncell=int(m.sum()))
    if npass == 0 and XR.shape == x.shape:
        w = wvol(nl)
        mm = M & m
        row['eE'] = float((w * np.abs(x - XR))[mm].sum() / (w * np.abs(XR))[mm].sum())
        big = mm & (np.abs(XR) >= 1e-6 * np.abs(XR[mm]).max())
        row['emax'] = float((np.abs(x - XR)[big] / np.abs(XR)[big]).max())
    rows.append(row)


restore(); _g.Mesh.rtol = TOL; ps.on_check = watch
its = H.radiation(dt_rad)
ps.on_check = None
print(f"\nrun tolerance {TOL:g}: {its} iterations in {1 + max(r['npass'] for r in rows)} passes\n")
print("pass  it   max-rel    weighted   p99.9      p99        cells>tol  worst: level x/Ef     x/max      "
      "| pass-0 error: E-weighted  max(E>1e-6 max)")
for r in rows:
    e = f"| {r['eE']:.2e}  {r['emax']:.2e}" if 'eE' in r else ""
    print(f"{r['npass']:3d} {r['it']:4d}   {r['r']:.2e}  {r['w']:.2e}  {r['p999']:.2e}  {r['p99']:.2e}  "
          f"{r['nbad']:7d}    {r['lev']:2d}  {r['xEf']:9.2e}  {r['xmax']:.2e}  {e}", flush=True)
print("\nSUMMARY")
for p in sorted(set(r['npass'] for r in rows)):
    R = [r for r in rows if r['npass'] == p]
    print(f"pass {p}: {R[-1]['it']} iterations; weighted measure first below {TOL:g} at "
          f"{next((r['it'] for r in R if r['w'] <= TOL), 'never')}, below {TOL / 10:g} at "
          f"{next((r['it'] for r in R if r['w'] <= TOL / 10), 'never')}; p99.9 below {TOL:g} at "
          f"{next((r['it'] for r in R if r['p999'] <= TOL), 'never')}")
R0 = [r for r in rows if r['npass'] == 0 and 'eE' in r]
if R0:
    fin = R0[-1]
    print(f"pass 0 at its stop ({fin['it']} it): error E-weighted {fin['eE']:.2e}, max {fin['emax']:.2e}; "
          f"first check with E-weighted error <= that: it {next(r['it'] for r in R0 if r['eE'] <= fin['eE'])}")
