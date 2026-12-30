# Which starsim GPU kernels use float64 atomics (test only; PRINCIPLES.md rule 8).
#   python tools/t_ptxscan.py      env CKPT_RUN (default runs/fhc_100k_keep), CKPT_FILE (default
#   ckpt_00028838.npz there), RADSUMS (atomic|tree, default tree), KICKSUMS (atomic|tree, default
#   atomic; --kick-sums), RADFUSED=1, RADFP64=1 (--rad-fp64), RADCG64=1 (--rad-cg64), RADLEAN=1 (--rad-lean), NBIG big steps
#   (default 1); CUDA only; writes the PTX into a temporary folder, deleted afterwards
# Every kernel a run compiles is compiled during one big step from the checkpoint (plus
# deposit/locals/radiation set-up); Taichi writes the PTX of each.  Per kernel, the atomic
# instructions on 64-bit floats are listed:
#   atom/red ... .f64  hardware float64 atomic add (fast on the GTX 1050, slow on RTX 3090,
#                      absent on targets Taichi 1.7.4 does not know: RTX 40xx/50xx, H100)
#   atom ... .cas.b64  compare-and-swap loop (float64 max/min on every GPU; on unknown
#                      targets also every float64 add) - slow under contention
# PASS: none of the kernels of the packed radiation CG used by the run's options contains one
# (with RADSUMS=tree: resid_precond_t, dot_pAp_t, update_t, rel_t, matvec, newdir).  The
# whole list is the inventory of the other float64 atomic sums still in the code.
# With KICKSUMS=tree also PASS only if kick_rung_t has none.  With COMPDRIFT=1 (--compensated-drift
# on) also PASS only if the compensated drift kernel (_drift_c) was compiled and has none.
import os as _o, sys as _s, re, glob, json, shutil, tempfile
ROOT = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path.insert(0, ROOT)
import numpy as np
import taichi as ti

run = _o.path.abspath(_o.environ.get('CKPT_RUN', _o.path.join(ROOT, 'runs/fhc_100k_keep')))
ck = _o.path.abspath(_o.environ.get('CKPT_FILE') or _o.path.join(run, 'ckpt_00028838.npz'))
RADSUMS = _o.environ.get('RADSUMS', 'tree')
KICKSUMS = _o.environ.get('KICKSUMS', 'atomic')
COMPDRIFT = _o.environ.get('COMPDRIFT') == '1'
NBIG = int(_o.environ.get('NBIG', '1'))
work = tempfile.mkdtemp(prefix='starsim_ptxscan_')
_init = ti.init


def _init_asm(*a, **k):                  # Simulation's ti.init, with the PTX written out
    k.update(print_kernel_asm=True, offline_cache=False)
    return _init(*a, **k)


ti.init = _init_asm
from starsim.run import Simulation
from starsim import grid as _grid

cfg = json.load(open(_o.path.join(run, 'config.json')))
cfg.update(arch='cuda', profile=False)
if _o.environ.get('RADFP64') == '1':     # --rad-fp64: float64 radiation fields and solver
    cfg['rad_fp64'] = True
state = dict(np.load(ck))
_o.chdir(work)                           # Taichi writes taichi_kernel_nvptx_*.ptx into the cwd
sim = Simulation(cfg, state=state)
H, g = sim.H, sim.gas
_grid.Mesh.rtol = float(cfg.get('rad_rtol', 1e-3) or 1e-3)
H.fast_radiation = bool(cfg.get('fast_radiation', False))
H.rad_fused = _o.environ.get('RADFUSED') == '1'
H.rad_sums = RADSUMS
H.kick_sums = KICKSUMS
H.rad_cg64 = _o.environ.get('RADCG64') == '1'
H.rad_lean = _o.environ.get('RADLEAN') == '1'                # --rad-lean on
H.rad_precond = _o.environ.get('RADPREC', 'jacobi')          # --rad-precond (poly: 8 Dec)
H.compensated_drift = COMPDRIFT
H.sph_balsara = _o.environ.get('BALSARA') == '1'            # --sph-balsara on
if _o.environ.get('COLLAM') == '1':                            # --coll-angmom on, --pair-fix on
    H.gas.pair_fix = True; H.gas.enable_coll_angmom()
if _o.environ.get('KPSPIN') == '1':                            # --kp-spin on, --sph-reach 4
    H.gas.enable_kp_spin(); H.sph_reach = 4
kr = float(cfg.get('kp_rho', 0) or 0)
if kr > 0:                               # as run.py main()
    H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
    g.kp_lev[None] = 0
    ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
    meth = cfg.get('kp_method', 'mesh') or 'mesh'
    H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[meth]; H.kp_ngb = int(cfg.get('kp_ngb', 64) or 64)
    H.sph_nlist = bool(cfg.get('sph_nlist', False)) and meth == 'sph'
    H.sph_relax = int(cfg.get('sph_relax', 3))
    sim._locals_ok = False
sim.prof.report = lambda reset=True: ""
for _ in range(NBIG):
    sim.advance()
ti.sync()
cc = ti.lang.impl.get_cuda_compute_capability()
pat = re.compile(r'\b(?:atom|red)(?:\.global|\.shared)?\.(?:add|max|min|exch)\.f64\b|\batom(?:\.global|\.shared)?\.cas\.b64\b')
rows = {}
seen = set()
files = sorted(glob.glob('taichi_kernel_nvptx_*.ptx'))
for f in files:
    txt = open(f, errors='replace').read()
    ents = re.findall(r'\.entry\s+([A-Za-z0-9_]+)', txt)
    if not ents:
        continue
    for blk in re.split(r'(?=\.entry\s)', txt)[1:]:
        name = re.match(r'\.entry\s+([A-Za-z0-9_]+)', blk).group(1)
        base = re.sub(r'_c\d+_\d+_kernel_\d+_\w+$', '', name)
        seen.add(base)
        hits = sorted(set(m.group(0) for m in pat.finditer(blk)))
        if hits:
            rows.setdefault(base, set()).update(hits)
_o.chdir(ROOT)
shutil.rmtree(work, ignore_errors=True)
print(f"\nGPU sm_{cc}; {len(files)} PTX modules compiled during {NBIG} big step(s); --rad-sums {RADSUMS}, "
      f"fused {H.rad_fused}")
print(f"kernels with float64 atomics or 64-bit compare-and-swap: {len(rows)}")
for b in sorted(rows):
    print(f"  {b:44s} {', '.join(sorted(rows[b]))}")
cg = (['resid_precond_t', 'dot_pAp_t', 'update_t', 'rel_t'] if RADSUMS == 'tree'
      else ['resid_precond', 'dot_pAp', 'update', 'rel']) + (['matvec_t', 'make_diag_t'] if RADSUMS == 'tree' and '1' in (_o.environ.get('RADFP64'), _o.environ.get('RADCG64')) else ['matvec_a']) + ['newdir'] + (['matvec_dot_t', 'newdir_lean'] if _o.environ.get('RADLEAN') == '1' else []) + (['poly_y', 'poly_t'] if H.rad_precond == 'poly' else [])
bad = [b for b in rows if b in cg]
if H.rad_precond == 'poly':
    bad += [b + ' (not compiled)' for b in ('poly_y', 'poly_t') if not any(x.startswith(b) for x in seen)]
print(f"packed radiation CG kernels ({', '.join(cg)}): "
      f"{'PASS - no float64 atomics' if not bad else 'FAIL - ' + ', '.join(bad)}")
if KICKSUMS == 'tree':
    kb = [b for b in rows if b.startswith('kick_rung')]
    print(f"kick kernels (--kick-sums tree): "
          f"{'PASS - no float64 atomics' if not kb else 'FAIL - ' + ', '.join(kb)}")
if COMPDRIFT:
    dc = [b for b in seen if b.startswith('_drift_c') or 'drift_c' in b]
    db = [b for b in rows if 'drift_c' in b]
    print(f"compensated drift kernel (--compensated-drift on): "
          f"{'FAIL - not compiled' if not dc else ('PASS - no float64 atomics (' + ', '.join(sorted(dc)) + ')') if not db else 'FAIL - ' + ', '.join(db)}")
if H.sph_balsara:
    bs = [b for b in seen if 'balsara' in b]; bb = [b for b in rows if 'balsara' in b]
    print(f"Balsara kernel (--sph-balsara on): "
          f"{'FAIL - not compiled' if not bs else ('PASS - no float64 atomics' if not bb else 'FAIL - ' + ', '.join(bb))}")
