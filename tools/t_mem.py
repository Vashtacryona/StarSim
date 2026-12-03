# GPU memory per refinement level: load a checkpoint, set up as run.py does, then add
# levels one at a time (as maybe_refine would) and report the process's GPU memory
# (Windows counters: dedicated and shared) after each.  Answers whether the next
# level fits and what each costs.  Test only: the state is not saved.
#   env CKPT_RUN (folder with config.json), CKPT_FILE, STARSIM_ARCH=cuda, FASTRAD=1, SPH_NLIST=1,
#       NADV (big steps with advance() before adding levels), MEMFRAC (Taichi
#       device_memory_fraction instead of run.py's 0.7)
#   python tools\t_mem.py NADD
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
import json, glob, subprocess, numpy as np
import taichi as ti
if _o.environ.get('MEMFRAC'):                     # override run.py's device_memory_fraction
    _init0 = ti.init
    def _init(*a, **k):
        k['device_memory_fraction'] = float(_o.environ['MEMFRAC']); return _init0(*a, **k)
    ti.init = _init
from starsim.run import Simulation


def gpu_mb():
    """dedicated, shared GPU memory of this process [MB] (Windows performance counters)"""
    pid = _o.getpid()
    ps = (f'$c = Get-Counter "\\GPU Process Memory(pid_{pid}*)\\Dedicated Usage","\\GPU Process Memory(pid_{pid}*)\\Shared Usage";'
          '$d=0;$s=0; foreach($x in $c.CounterSamples){ if($x.Path -like "*dedicated*"){$d+=$x.CookedValue}else{$s+=$x.CookedValue} };'
          '"{0} {1}" -f [int]($d/1MB), [int]($s/1MB)')
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.split()
    return (int(out[0]), int(out[1])) if len(out) == 2 else (-1, -1)


run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2')
cfg = json.load(open(_o.path.join(run, 'config.json')))
cfg.update(arch=_o.environ.get('STARSIM_ARCH', 'cpu'), profile=False)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
print(f"after load: levels {len(H.levels)}, particle slots {g.n_max}, GPU dedicated/shared {gpu_mb()} MB", flush=True)
# as run.py main(), then one radiation solve and one SPH evaluation so the lazily
# allocated parts (packed radiation arrays, neighbour lists) exist
H.safe_mode = True
kr = float(cfg['kp_rho'])
H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
g.kp_lev[None] = 0
ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[cfg['kp_method']]; H.kp_ngb = int(cfg.get('kp_ngb', 64))
H.sph_nlist = _o.environ.get('SPH_NLIST', '1') == '1'
H.fast_radiation = _o.environ.get('FASTRAD', '1') == '1'
H.deposit(); H.gravity()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
H.kp_setup(); H.kp_forces()
print(f"after SPH set-up: GPU {gpu_mb()} MB", flush=True)
H.radiation(1e7)
print(f"after a radiation solve (fast {H.fast_radiation}): GPU {gpu_mb()} MB", flush=True)


def pending():
    """fields declared but not yet allocated (Taichi allocates them at the next kernel compile)"""
    from taichi.lang import impl as _impl
    fb = _impl._root_fb
    tot = 0; rows = []
    for c in fb.root._get_children():
        n = int(np.prod(c.shape)) if c.shape else 1
        b = n * c._cell_size_bytes
        tot += b; rows.append((b, c.shape, str(c._get_children()[0]._dtype) if c._get_children() else '?'))
    rows.sort(reverse=True)
    return tot, rows[:8], len(rows)


_add0 = H.add_level
def _add(*a, **k):
    tot, rows, n = pending()
    print(f"  add_level: {n} pending field blocks, {tot / 2**20:.1f} MB; largest {[(round(b / 2**20, 1), sh, dt) for b, sh, dt in rows]}", flush=True)
    return _add0(*a, **k)
H.add_level = _add
sim._locals_ok = True
sim.cfg['radiation'] = cfg.get('radiation', True)
for i in range(int(_o.environ.get('NADV', '0'))):
    try:
        sim.advance()
    except Exception as e:
        print(f"big step {i} FAILED (levels {len(H.levels)}): {str(e)[:160]}  GPU {gpu_mb()} MB", flush=True)
        raise SystemExit
    print(f"after big step {i}: levels {len(H.levels)}, GPU {gpu_mb()} MB", flush=True)
for i in range(int(_s.argv[1]) if len(_s.argv) > 1 else 3):
    try:
        H.add_level(); H.deposit(); H.gravity()
        print(f"level {len(H.levels)} added: GPU dedicated/shared {gpu_mb()} MB", flush=True)
    except Exception as e:
        print(f"adding level {len(H.levels) + 1} FAILED: {str(e)[:160]}", flush=True)
        print(f"GPU at failure {gpu_mb()} MB", flush=True)
        # what can still be allocated: blocks of 64, 16, 4 MB
        got = []
        for mb in (64, 16, 4):
            k = 0
            while k < 64:
                try:
                    a = ti.field(ti.f32, mb * 262144); a.fill(0.0); ti.sync(); got.append(a); k += 1
                except Exception:
                    break
            print(f"  then allocated {k} more blocks of {mb} MB; GPU {gpu_mb()} MB", flush=True)
        break
