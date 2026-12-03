# Packed radiation solver sizing (3 Dec): the solver's arrays now hold the thick levels
# plus two (was: all max_levels) and are freed and rebuilt when more levels become thick.
# From one state, the same radiation step with
#   A, A2  the old sizing (L = max_levels), twice: run-to-run scatter (GPU atomics)
#   B      the new sizing (thick levels + 2)
#   C      after a forced rebuild (solver first made for 1 level, so the solve must free
#          it and build a new one; Taichi then recompiles every kernel)
# PASS if B and C differ from A no more than A2 does, and GPU memory does not grow over
# five forced rebuilds.
#   env CKPT_RUN, CKPT_FILE, STARSIM_ARCH=cuda, RADRTOL (solver tolerance; default 1e-6 here, so
#       the solver's own scatter - ~1e-4 at the run default 1e-3 - does not hide a difference)
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, time, glob, subprocess, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim.radpack import PackedSolver
from starsim import grid as _g
from starsim.constants import yr
_g.Mesh.rtol = float(_o.environ.get('RADRTOL', '1e-6'))


def gpu_mb():
    """dedicated, shared GPU memory of this process [MB] (Windows performance counters)"""
    pid = _o.getpid()
    ps = (f'$c = Get-Counter "\\GPU Process Memory(pid_{pid}*)\\Dedicated Usage","\\GPU Process Memory(pid_{pid}*)\\Shared Usage";'
          '$d=0;$s=0; foreach($x in $c.CounterSamples){ if($x.Path -like "*dedicated*"){$d+=$x.CookedValue}else{$s+=$x.CookedValue} };'
          '"{0} {1}" -f [int]($d/1MB), [int]($s/1MB)')
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.split()
    return (int(out[0]), int(out[1])) if len(out) == 2 else (-1, -1)


run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
H.deposit()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
H.deposit()
H.fast_radiation = True
dts = H.level_timesteps(cfg['cfl'], cfg['ff_frac'])
dt_rad = cfg.get('rad_every', 4) * float(np.nanmin(dts)) * yr
n = g.n[None]
saved = ([l.E.to_numpy() for l in H.levels], [l.Td.to_numpy() for l in H.levels],
         [l.tally.to_numpy() for l in H.levels], g.v.to_numpy(), g.e.to_numpy())
saved_H = (float(H.L_out), int(H.k_thick))


def restore():
    for l, E, Td, t in zip(H.levels, *saved[:3]):
        l.E.from_numpy(E); l.Td.from_numpy(Td); l.tally.from_numpy(t)
    g.v.from_numpy(saved[3]); g.e.from_numpy(saved[4])
    H.L_out, H.k_thick = saved_H


def solve(L=None):
    """L: give the hierarchy a solver of L levels first (None: keep what it has)"""
    if L is not None:
        old = getattr(H, '_packed', None)
        if old is not None:
            old.release()
        H._packed = PackedSolver(H.N, L, _g.RAD_FP)
    restore(); ti.sync(); t0 = time.perf_counter()
    it = H.radiation(dt_rad); ti.sync(); t = time.perf_counter() - t0
    tal = sum(l.tally.to_numpy() for l in H.levels) - sum(saved[2])
    return dict(t=t, it=it, L=H._packed.L, q=tal[3], esc=tal[2],
                E=[l.E.to_numpy().astype(np.float64) for l in H.levels])


nthick = len(H.levels) - H.k_thick
print(f"levels {len(H.levels)}, thick {nthick}, max_levels {H.max_levels}; GPU {gpu_mb()} MB", flush=True)
A = solve(H.max_levels); A = solve(); m_old = gpu_mb()          # first call compiles
A2 = solve()
H._packed.release(); H._packed = None
B = solve(); m_new = gpu_mb()                                     # hierarchy builds thick + 2
C = solve(1)                                                      # 1 level: the solve must rebuild
print(f"solver levels: A {A['L']}, B {B['L']}, C {C['L']} (rebuilt from 1); GPU with old sizing {m_old}, new {m_new} MB",
      flush=True)


def diff(X, Y):
    r = 0.0
    for j in range(H.k_thick, len(H.levels)):
        unc = H.levels[j].covered.to_numpy() == 0
        a = X['E'][j][unc]; b = Y['E'][j][unc]
        r = max(r, float(np.abs(a - b).sum() / max(np.abs(a).sum(), 1e-300)))
    return r


ref = diff(A, A2)
C2 = solve()                                                      # again, no rebuild
D = solve(H.max_levels)                                           # old sizing again (another rebuild)
D2 = solve()
print(f"after rebuilds: C2-C {diff(C, C2):.2e}  D-C {diff(C, D):.2e}  D2-D {diff(D, D2):.2e}  D-A {diff(A, D):.2e}"
      f"   iterations C2 {C2['it']} D {D['it']} D2 {D2['it']}", flush=True)
print(f"CG iterations A {A['it']} A2 {A2['it']} B {B['it']} C {C['it']}")
print(f"E field, energy-weighted relative difference: A2-A {ref:.2e}  B-A {diff(A, B):.2e}  C-A {diff(A, C):.2e}")
for k in ('q', 'esc'):
    print(f"  {k}: A {A[k]:+.6e}  A2 {A2[k]:+.6e}  B {B[k]:+.6e}  C {C[k]:+.6e}")
ok = diff(A, B) <= max(2 * ref, 1e-6) and diff(A, C) <= max(2 * ref, 1e-6)
mem = [gpu_mb()]
for i in range(5):
    solve(1)
    mem.append(gpu_mb())
print(f"GPU (dedicated, shared) MB over five forced rebuilds: {mem}")
grow = mem[-1][0] + mem[-1][1] - (mem[0][0] + mem[0][1])
print("PASS" if ok and grow < 50 else "FAIL", f"(results within 2x scatter: {ok}; memory growth {grow} MB)", flush=True)
