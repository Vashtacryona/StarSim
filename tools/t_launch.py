# Where a substep's kernel calls, GPU tasks and host reads come from (test only).
#   python tools/t_launch.py      env CKPT_RUN (default runs/fhc_100k_keep), CKPT_FILE (default
#   ckpt_00028838.npz there), STARSIM_ARCH (default cuda), RADFUSED=1, NSTEP sub-steps profiled
#   (default: one big step), opt-in speed flags as env: LEVLOOP=1, GPUFFT=1, FEWREADS=1
# 1. one warm-up big step (compiles); 2. one big step under cProfile + the kernel profiler:
#    per Taichi kernel: Python calls and GPU tasks per substep, GPU ms per substep;
#    per Python function: host reads (field[None] / to_numpy / kernels returning a value).
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
import json, time, re, cProfile, pstats, io
import numpy as np
ARCH = _o.environ.get('STARSIM_ARCH', 'cuda')
import taichi as ti
from starsim.run import Simulation

run = _o.environ.get('CKPT_RUN', 'runs/fhc_100k_keep')
cfg = json.load(open(_o.path.join(run, 'config.json')))
cfg.update(arch=ARCH, profile=True, kernel_profiler=True)
for k, e in (('lev_loops', 'LEVLOOP'), ('gpu_fft', 'GPUFFT'), ('few_reads', 'FEWREADS'), ('rad_fused', 'RADFUSED')):
    if e in _o.environ:
        cfg[k] = _o.environ[e] == '1'
ck = _o.environ.get('CKPT_FILE') or _o.path.join(run, 'ckpt_00028838.npz')
sim = Simulation(cfg, state=dict(np.load(ck)))
H = sim.H; g = sim.gas
from starsim import grid as _grid
_grid.Mesh.rtol = float(cfg.get('rad_rtol', 1e-3) or 1e-3)
H.fast_radiation = bool(cfg.get('fast_radiation', False))
H.rad_fused = bool(cfg.get('rad_fused', False))
for k in ('lev_loops', 'gpu_fft', 'few_reads'):
    setattr(H, k, bool(cfg.get(k, False)))
kr = float(cfg.get('kp_rho', 0) or 0)
if kr > 0:                                           # as run.py main()
    H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
    g.kp_lev[None] = 0
    ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
    meth = cfg.get('kp_method', 'mesh') or 'mesh'
    H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[meth]; H.kp_ngb = int(cfg.get('kp_ngb', 64) or 64)
    H.sph_nlist = bool(cfg.get('sph_nlist', False)) and meth == 'sph'
    H.sph_relax = int(cfg.get('sph_relax', 3))
    sim._locals_ok = False
sim.prof.report = lambda reset=True: ""
sim.advance(); ti.sync()                       # warm-up
ti.profiler.clear_kernel_profiler_info()
s0 = sim.step
pr = cProfile.Profile()
t0 = time.perf_counter()
pr.enable(); sim.advance(); ti.sync(); pr.disable()
wall = time.perf_counter() - t0
ns = sim.step - s0
from taichi.profiler.kernel_profiler import get_default_kernel_profiler
kp = get_default_kernel_profiler(); kp._update_records()
tasks, gms, calls = {}, {}, {}
for r in kp._traced_records:
    base = re.sub(r'_c\d+_\d+_kernel_\d+_\w+$', '', r.name)
    tasks[base] = tasks.get(base, 0) + 1
    gms[base] = gms.get(base, 0.0) + r.kernel_time
    if re.search(r'_kernel_0_', r.name):
        calls[base] = calls.get(base, 0) + 1
print(f"\n{ns} substeps, wall {wall:.1f} s with cProfile + kernel profiler ({1e3 * wall / ns:.0f} ms per substep)")
print(f"kernel calls {sum(calls.values()) / ns:.0f}, GPU tasks {sum(tasks.values()) / ns:.0f}, "
      f"GPU {sum(gms.values()) / ns:.0f} ms per substep")
print(f"{'kernel':40s} {'calls':>7s} {'tasks':>7s} {'GPU ms':>8s}   (per substep)")
for b in sorted(tasks, key=lambda b: -tasks[b])[:45]:
    print(f"{b[:40]:40s} {calls.get(b, 0) / ns:7.1f} {tasks[b] / ns:7.1f} {gms[b] / ns:8.2f}")
st = pstats.Stats(pr)
# host reads: who calls field __getitem__ / to_numpy / ti.sync paths
rows = []
for (fn, ln, name), (cc, nc, tt, ct, callers) in st.stats.items():
    if name in ('to_numpy', '__getitem__') and ('taichi' in fn):
        for (cfn, cln, cname), v in callers.items():
            if 'starsim' in cfn:
                rows.append((v[0] / ns, f"{_o.path.basename(cfn)}:{cln} {cname} -> {name}"))
print("\nhost reads per substep by caller (field[None] / to_numpy):")
for n, s in sorted(rows, reverse=True)[:30]:
    print(f"  {n:7.1f}  {s}")
out = io.StringIO()
pstats.Stats(pr, stream=out).sort_stats('cumulative').print_stats(r'starsim', 40)
print("\ncProfile, cumulative, starsim functions:")
print("\n".join(out.getvalue().splitlines()[:70]))
