# --compensated-drift kernel test (7 Dec 2026): drift every particle of a checkpoint NSUB times with
# a fixed substep and no forces (velocities constant), with the original drift and with
# Mesh.drift_c, and compare the final positions with a float64 reference x0 + N v dt.
#   $env:STARSIM_ARCH="cuda"; python tools\t_drift.py
#   env CKPT_RUN, CKPT_FILE (default fhc_100k_keep ckpt 28838), NSUB (default 64),
#   DTS = substeps in seconds, comma list (default 229527,57382: the mean substep there and a
#   rung 4x finer; NEXT_STEPS "float32 positions lose ...").
# Errors are measured in units of the float32 spacing (ulp) at each final position: the best a
# float32 position can do is 0.5 ulp.  PASS: compensated drift within 1 ulp everywhere (the
# residual is carried, so the error must not grow with NSUB), and the original drift visibly
# worse (else the test could not see the problem).
import os as _o, sys as _s, json
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
import numpy as np
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
run = _o.environ.get('CKPT_RUN', 'runs/fhc_100k_keep')
ck = _o.environ.get('CKPT_FILE') or _o.path.join(run, 'ckpt_00028838.npz')
NSUB = int(_o.environ.get('NSUB', '64'))
DTS = [float(x) for x in _o.environ.get('DTS', '229527,57382').split(',')]
from starsim.run import Simulation
from starsim import grid as _grid
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
st0 = dict(np.load(ck))
sim = Simulation(cfg, state=st0)
g, root = sim.gas, sim.H.root
base = g.get_state()
ok = base['m'] > 0
x0 = base['x'].astype(np.float64)
YR = 3.15576e7
print(f"arch {ARCH}, {ck}, {int(ok.sum())} particles, {NSUB} substeps per test", flush=True)
res = {}
for dts in DTS:
    dt_yr = np.float32(dts / YR)
    fac = np.float64(np.float32(_grid.AU_YR_PER_KMS) * dt_yr)        # as the kernel: f32 product
    xref = x0 + base['v'].astype(np.float64) * fac * NSUB
    for mode in ('original', 'compensated'):
        stt = dict(base); stt['xr'] = np.zeros_like(base['x'])
        g.set_state(stt)
        f = root.drift_c if mode == 'compensated' else root.drift
        lost = 0
        for _ in range(NSUB):
            lost += int(f(float(dt_yr)))
        x = g.x.to_numpy()[:len(base['m'])].astype(np.float64)
        alive = ok & (g.m.to_numpy()[:len(base['m'])] > 0)
        ulp = np.spacing(np.abs(xref).astype(np.float32)).astype(np.float64)
        e = np.abs(x - xref)[alive] / ulp[alive]
        mv = np.abs(xref - x0)[alive]
        rel = np.abs(x - xref)[alive].sum(1) / np.maximum(mv.sum(1), 1e-300)
        frozen = ((np.abs(x - x0)[alive] == 0) & (mv > 0)).mean()
        res[(dts, mode)] = e.max()
        print(f"dt {dts:9.0f} s  {mode:11s}: error in ulp: median {np.median(e):.2f}, 99.9% {np.quantile(e, 0.999):.2f}, "
              f"max {e.max():.2f};  median error / move {np.median(rel):.2e};  components never moved {frozen:.3f};  "
              f"left the box {lost}", flush=True)
okc = all(res[(d, 'compensated')] <= 1.0 for d in DTS)
seen = any(res[(d, 'original')] > 4.0 for d in DTS)
print(("PASS" if okc and seen else "FAIL") + f": compensated max error {max(res[(d, 'compensated')] for d in DTS):.2f} ulp "
      f"(must be <= 1); original max {max(res[(d, 'original')] for d in DTS):.1f} ulp (must be > 4 to show the problem)")
