# GPU check and speed benchmark for a new machine (e.g. a rented RTX 5090).  Test only.
#   python tools/bench_gpu.py [NBIG]     NBIG timed big steps after one warm-up step (default 1)
#   env CKPT_RUN   run folder with config.json (default runs/fhc_100k_keep)
#       CKPT_FILE  checkpoint (default: newest .npz in CKPT_RUN or CKPT_RUN/checkpoints)
#       STARSIM_ARCH (default cuda), KPROF=1 Taichi kernel profiler (GPU-busy fraction)
#       RADFUSED=1, RADPREC=mg (packed radiation options, default: as config.json), MG=s,c,omega
#       LEVLOOP=1, GPUGRAV=1, FEWREADS=1 (launch/wait reductions); ALLFAST=1 sets all four
#       RADFP64=1 (--rad-fp64: float64 radiation), RADCG64=1 (--rad-cg64: float64 CG vectors), RADSUMS=tree|atomic (--rad-sums; default: as config.json), KICKSUMS=tree|atomic (--kick-sums), COMPDRIFT=1 (--compensated-drift on), CELLSCAN=tiled (--cell-scan), RADLEAN=1 (--rad-lean on)
#       RADRTOL=x (--rad-rtol; default: as config.json), RADATOL=x (--rad-atol; 0 = off), RADPREC=poly (--rad-precond poly)
#       Several flag sets in one go: tools/bench_flags.py
# 1. environment: GPU, driver, Taichi, CuPy FFT against numpy (must agree)
# 2. fixed costs: launching an empty kernel, waiting for a number from the GPU
# 3. from the checkpoint, set up like starsim/run.py (kinetic pressure, SPH list, packed
#    radiation, tolerance, gravity settings from config.json): one warm-up big step
#    (compiles the GPU code), then NBIG timed big steps: ms per substep, simulated years
#    per wall hour, the run's own stage profile, and with KPROF=1 how much of the wall time
#    the GPU is busy computing (the rest is CPU/launch/wait overhead).
# starsim/ is not changed.
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
import json, time, glob, platform, subprocess
import numpy as np

ARCH = _o.environ.get('STARSIM_ARCH', 'cuda')
KPROF = _o.environ.get('KPROF', '0') == '1'
NBIG = int(_s.argv[1]) if len(_s.argv) > 1 else 1

print("== 1. environment", flush=True)
print("python", platform.python_version(), platform.system(), platform.machine(), "| cpu:", platform.processor() or "?")
try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                        "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
    print("nvidia-smi:", q.stdout.strip() or q.stderr.strip())
except Exception as e:
    print("nvidia-smi not available:", e)
try:
    import cupy as cp
    a = np.random.default_rng(0).standard_normal((128, 128, 128)).astype(np.float32)
    f_gpu = cp.asnumpy(cp.fft.rfftn(cp.asarray(a)))
    f_cpu = np.fft.rfftn(a)
    err = np.abs(f_gpu - f_cpu).max() / np.abs(f_cpu).max()
    print(f"cupy {cp.__version__}: FFT vs numpy max rel. difference {err:.1e}", "PASS" if err < 1e-5 else "FAIL")
except Exception as e:
    print("cupy FFT FAILED (gravity FFTs would run on the CPU):", repr(e))

import taichi as ti
from starsim.run import Simulation
from starsim.constants import yr

run = _o.environ.get('CKPT_RUN', 'runs/fhc_100k_keep')
cfg = json.load(open(_o.path.join(run, 'config.json')))
cfg.update(arch=ARCH, profile=True, kernel_profiler=KPROF)
if 'RADFP64' in _o.environ:                          # --rad-fp64 (radiation precision)
    cfg['rad_fp64'] = _o.environ['RADFP64'] == '1'
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, '*.npz')) +
                                           glob.glob(_o.path.join(run, 'checkpoints', '*.npz')))[-1]
print("checkpoint", ck, "| arch", ARCH, "| kernel profiler", KPROF, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck)))       # calls ti.init
H = sim.H; g = sim.gas

# a small correctness check of the Taichi backend
xf = ti.field(ti.f32, 1 << 20)
xf.from_numpy(np.arange(1 << 20, dtype=np.float32) % 1000)
@ti.kernel
def _sum() -> ti.f64:
    s = ti.f64(0.0)                                  # f64 accumulator (a plain 0.0 is f32)
    for i in xf:
        s += ti.f64(xf[i])
    return s
ref = float((np.arange(1 << 20) % 1000).sum())
print(f"taichi {ti.__version__}: kernel sum {_sum():.0f} vs {ref:.0f}", "PASS" if abs(_sum() - ref) < 1 else "FAIL", flush=True)

print("\n== 2. fixed costs", flush=True)
@ti.kernel
def _noop():
    pass
@ti.kernel
def _one() -> ti.f32:
    return xf[3]
for f in (_noop, _one):
    f()
ti.sync(); t0 = time.perf_counter()
for _ in range(3000):
    _noop()
ti.sync(); t_launch = (time.perf_counter() - t0) / 3000
t0 = time.perf_counter()
for _ in range(1000):
    _one()
t_wait = (time.perf_counter() - t0) / 1000
print(f"empty kernel launch {1e6 * t_launch:.1f} us;  kernel returning a number (launch + wait) {1e6 * t_wait:.1f} us")

print("\n== 3. run from the checkpoint", flush=True)
H.safe_mode = True
from starsim import grid as _grid
_grid.Mesh.rtol = float(_o.environ.get('RADRTOL') or cfg.get('rad_rtol', 1e-3) or 1e-3)
_ra = float(_o.environ.get('RADATOL') or cfg.get('rad_atol') or 0)
H.rad_atol = _ra if _ra > 0 else None                # --rad-atol
H.fast_radiation = bool(cfg.get('fast_radiation', False))
H.rad_fused = _o.environ.get('RADFUSED', '1' if cfg.get('rad_fused') else '0') == '1'
H.rad_precond = _o.environ.get('RADPREC', cfg.get('rad_precond', 'jacobi') or 'jacobi')
H.rad_sums = _o.environ.get('RADSUMS', cfg.get('rad_sums', 'atomic') or 'atomic')
H.rad_cg64 = _o.environ.get('RADCG64', '1' if cfg.get('rad_cg64') else '0') == '1'
H.kick_sums = _o.environ.get('KICKSUMS', cfg.get('kick_sums', 'atomic') or 'atomic')
H.compensated_drift = _o.environ.get('COMPDRIFT', '1' if cfg.get('compensated_drift') else '0') == '1'
g.cell_scan = _o.environ.get('CELLSCAN', cfg.get('cell_scan', 'blocks') or 'blocks')
H.rad_lean = _o.environ.get('RADLEAN', '1' if cfg.get('rad_lean') else '0') == '1'
_all = _o.environ.get('ALLFAST') == '1'
if _all:
    H.rad_fused = True
for _k, _e in (('lev_loops', 'LEVLOOP'), ('gpu_gravity', 'GPUGRAV'), ('few_reads', 'FEWREADS')):
    setattr(H, _k, _all or _o.environ.get(_e, '1' if cfg.get(_k) else '0') == '1')
if 'MG' in _o.environ:
    _m = _o.environ['MG'].split(','); H.rad_mg = (int(_m[0]), int(_m[1]), float(_m[2]))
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
print(f"levels {len(H.levels)}, particles {g.n[None]}, finest cell {H.finest.dx:.3g} AU, "
      f"fast radiation {H.fast_radiation} (fused {H.rad_fused}, precond {H.rad_precond}, sums {H.rad_sums}, kick sums {H.kick_sums}, few reads {H.few_reads}), "
      f"lev-loops {H.lev_loops}, gpu-gravity {H.gpu_gravity}, SPH list {getattr(H, 'sph_nlist', False)}, "
      f"stencil {g.grav_stencil}, rad-cg64 {H.rad_cg64}, compensated drift {H.compensated_drift}, cell scan {g.cell_scan}, rad-lean {H.rad_lean}, rad-rtol {_grid.Mesh.rtol:g}, rad-atol {H.rad_atol}", flush=True)

_report = sim.prof.report                    # advance() prints and resets it every 50 substeps:
sim.prof.report = lambda reset=True: ""      # keep the totals for the whole big step instead
rows = []
for i in range(NBIG + 1):
    if KPROF:
        ti.profiler.clear_kernel_profiler_info()
    ti.sync(); s0 = sim.step; t0 = time.perf_counter()
    dt = sim.advance()
    ti.sync(); wall = time.perf_counter() - t0; ns = sim.step - s0
    busy = ti.profiler.get_kernel_profiler_total_time() if KPROF else None
    tag = "warm-up (includes compiling)" if i == 0 else "timed"
    print(f"\nbig step {i} [{tag}]: {ns} substeps of {dt / max(ns, 1):.3g} yr on the finest rung, wall {wall:.1f} s "
          f"= {1e3 * wall / max(ns, 1):.0f} ms per substep, {dt / wall * 3600:.3g} simulated yr per hour", flush=True)
    if busy is not None:
        print(f"   GPU busy in kernels {busy:.1f} s = {100 * busy / wall:.0f}% of the wall time "
              f"(the rest: CPU work, kernel launches, waiting for results; the profiler itself "
              f"slows both - compare the wall time with a KPROF=0 run)", flush=True)
        from taichi.profiler.kernel_profiler import get_default_kernel_profiler; kpf = get_default_kernel_profiler(); kpf._update_records()   # one record per GPU task launch
        recs = kpf._traced_records
        cnt = {}
        for r in recs:
            cnt[r.name] = cnt.get(r.name, 0) + 1
        print(f"   GPU task launches: {len(recs)} = {len(recs) / max(ns, 1):.0f} per substep; "
              f"at {1e6 * t_launch:.0f} us each that is {len(recs) * t_launch / wall * 100:.0f}% of the wall time", flush=True)
        for nm, c in sorted(cnt.items(), key=lambda kv: -kv[1])[:12]:
            print(f"      {c / max(ns, 1):8.0f} per substep  {nm[:90]}", flush=True)
        tms = {}
        for r in recs:
            tms[r.name] = tms.get(r.name, 0.0) + r.kernel_time
        print("   GPU time by task (ms per substep):", flush=True)
        for nm, tt in sorted(tms.items(), key=lambda kv: -kv[1])[:15]:
            print(f"      {tt / max(ns, 1):8.1f} ms  {cnt[nm] / max(ns, 1):6.0f} launches  {nm[:80]}", flush=True)
        if i > 0:
            rows_launch = len(recs) / max(ns, 1)
    print(_report(), flush=True)
    if i > 0:
        rows.append((wall, ns, dt, busy))
if rows:
    W = sum(r[0] for r in rows); N = sum(r[1] for r in rows); D = sum(r[2] for r in rows)
    line = f"SUMMARY {ck}: {1e3 * W / N:.0f} ms per substep, {D / W * 3600:.3g} simulated yr per hour"
    if KPROF:
        B = sum(r[3] for r in rows)
        line += (f", GPU busy {100 * B / W:.0f}% (profiler on), {rows_launch:.0f} GPU task launches per substep, "
                 f"empty-kernel launch {1e6 * t_launch:.0f} us")
    print("\n" + line, flush=True)
