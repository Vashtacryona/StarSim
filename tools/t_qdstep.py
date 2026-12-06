# starsim under Quadrants vs Taichi: big steps from one checkpoint (test only, 6 Dec 2026).
# Run once in each environment and compare the RESULT lines:
#   .venv\Scripts\python tools\t_qdstep.py 1
#   .venv-qd\Scripts\python tools\qd_shim.py tools\t_qdstep.py 1
#   env STARSIM_ARCH (default cpu: on the GTX 1050 Quadrants cannot compile atomic adds, see
#   NEXT_STEPS "Quadrants"), CKPT_RUN, CKPT_FILE (default fhc_100k_keep ckpt 28838),
#   OPTS name=value,... (attributes of the hierarchy, e.g. rad_sums=tree)
# Step 1 includes compiling every kernel the run uses: it is the API-compatibility test.  Compare
# the end states (Etot, rho_c, T_c); 6 Dec CPU result: NEXT_STEPS "Quadrants".
# Quadrants keeps Taichi's random-number generator (6 Dec CPU: same rho_c, Etot to 6e-8 |Egrav|);
# expect close, not bit-identical, agreement.
import os as _o, sys as _s, json, time
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
import numpy as np
_s.argv = _s.argv[:2] if len(_s.argv) > 1 else _s.argv
NBIG = int(_s.argv[1]) if len(_s.argv) > 1 else 1
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
run = _o.environ.get('CKPT_RUN', 'runs/fhc_100k_keep')
ck = _o.environ.get('CKPT_FILE') or _o.path.join(run, 'ckpt_00028838.npz')
import taichi as ti                                         # Quadrants when started through qd_shim
LIB = ti.__name__
from starsim.run import Simulation
from starsim import grid as _grid
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
tw = time.perf_counter()
sim = Simulation(cfg, state=dict(np.load(ck)))
H, g = sim.H, sim.gas
_grid.Mesh.rtol = float(cfg.get('rad_rtol', 1e-3) or 1e-3)
H.fast_radiation = bool(cfg.get('fast_radiation', False))
for kv in filter(None, _o.environ.get('OPTS', '').split(',')):
    k, v = kv.split('=', 1); setattr(H, k, v)
kr = float(cfg.get('kp_rho', 0) or 0)
if kr > 0:                                                  # as run.py main()
    H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
    g.kp_lev[None] = 0
    ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
    meth = cfg.get('kp_method', 'mesh') or 'mesh'
    H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[meth]; H.kp_ngb = int(cfg.get('kp_ngb', 64) or 64)
    H.sph_nlist = bool(cfg.get('sph_nlist', False)) and meth == 'sph'
    H.sph_relax = int(cfg.get('sph_relax', 3))
    sim._locals_ok = False
print(f"library {LIB}, arch {ARCH}, checkpoint {ck}, set-up {time.perf_counter() - tw:.0f} s", flush=True)
# (no diagnostics before the first step: the deposits they read are not filled yet)
s0 = sim.step; t0 = time.perf_counter()
for ib in range(NBIG):
    tb = time.perf_counter()
    sim.advance(); ti.sync(); d = sim.diagnostics()
    print(f"  step {ib + 1}: {time.perf_counter() - tb:.0f} s, substeps {sim.step - s0}, rho_c {d['rho_max']:.6g}, "
          f"T_c {d['T_c']:.3f}, Etot {d['Etot']:.8g}, n {int(g.n[None]) if hasattr(g, 'n') else -1}",
          flush=True)
d1 = sim.diagnostics()
print("RESULT " + json.dumps(dict(lib=LIB, wall=time.perf_counter() - t0, substeps=sim.step - s0,
                                  Egrav=float(d1['Egrav']),
                                  rho_c=float(d1['rho_max']), T_c=float(d1['T_c']), Etot=float(d1['Etot']))), flush=True)
