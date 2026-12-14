# --sph-nlist check: the neighbour-list path must give the same SPH results as the cell
# search, up to float round-off.  From a checkpoint, the SPH evaluation is done three
# times from the identical state (h, hfix, slev restored before each):
#   A  cell search,  A2 cell search again (round-off baseline: GPU atomics sum in varying
#   order),  B  neighbour list.
# PASS if |B - A| is of the size of |A2 - A| for density, h, neighbour count, force,
# heating and signal speed.  Also times each evaluation.
#   python tools\t_nlist.py      env CKPT_RUN, CKPT_FILE, STARSIM_ARCH=cuda, SKIN, NLK, NLKMAX
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, time, glob, numpy as np
import taichi as ti
from starsim.run import Simulation

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
kr = float(cfg['kp_rho'])
H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
g.kp_lev[None] = 0
ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
H.kp_scheme = 2; H.kp_ngb = int(cfg.get('kp_ngb', 64))
H.sph_relax = int(_o.environ.get('SPH_RELAX', '3'))          # smoothing-length passes (all evaluations)
H.deposit(); H.gravity()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
H.kp_setup(); H.kp_forces()                  # first call: creates KPSPH, one-time w smoothing
sp = H.sph
if _o.environ.get('SKIN'):
    sp.nl_skin = float(_o.environ['SKIN'])
if _o.environ.get('NLK'):
    sp.nl_K = int(_o.environ['NLK'])
if _o.environ.get('NLKMAX'):
    sp.nl_kmax = int(_o.environ['NLKMAX'])      # 1: list build with 27 cells only
n = g.n[None]
h0, hf0, sl0 = sp.h.to_numpy(), sp.hfix.to_numpy(), sp.slev.to_numpy()


def evaluate(use_nl):
    sp.h.from_numpy(h0); sp.hfix.from_numpy(hf0); sp.slev.from_numpy(sl0)
    H.sph_nlist = use_nl
    ti.sync(); t0 = time.perf_counter()
    H.kp_forces()
    ti.sync(); dt = time.perf_counter() - t0
    rel = sp.rel.to_numpy()[:n] == 1
    out = dict(rho=sp.rho.to_numpy()[:n], h=sp.h.to_numpy()[:n], cnt=sp.cnt.to_numpy()[:n],
               a=g.akp.to_numpy()[:n], e=g.ekp.to_numpy()[:n], vsig=sp.vsig.to_numpy()[:n], rel=rel)
    return out, dt


A, tA = evaluate(False)
A2, tA2 = evaluate(False)
B, tB = evaluate(True)
B2, tB2 = evaluate(True)                       # second list call: kernels already compiled
print(f"time per evaluation: cell search {tA2*1e3:.0f} ms (first {tA*1e3:.0f}), "
      f"list {tB2*1e3:.0f} ms (first, with compile, {tB*1e3:.0f})", flush=True)
print("list statistics (per pass, summed over passes):", sp.nl_stats(),
      f"rows used {int(sp.nl_n[None])} of {sp.nl_cap}, K {sp.nl_K}, skin {sp.nl_skin}", flush=True)
rel = A['rel']; assert (rel == B['rel']).all()
kp = (g.kp.to_numpy()[:n] > 0.5)


def rel_err(x, y, mask):
    x = x[mask].astype(np.float64); y = y[mask].astype(np.float64)
    if x.ndim == 2:
        d = np.linalg.norm(x - y, axis=1); s = np.linalg.norm(x, axis=1)
    else:
        d = np.abs(x - y); s = np.abs(x)
    scale = np.median(s[s > 0]) if (s > 0).any() else 1.0
    return np.max(d) / scale, np.median(d) / scale


ok = True
print(" quantity   max|A2-A|/typ   max|B-A|/typ   median|B-A|/typ   (typ = median |A|)")
for k, mask in [('rho', rel), ('h', rel), ('cnt', rel), ('a', kp), ('e', kp), ('vsig', kp)]:
    base, _ = rel_err(A2[k], A[k], mask); dmax, dmed = rel_err(B[k], A[k], mask)
    flag = dmax <= max(10 * base, 1e-5)
    ok &= flag
    print(f" {k:6s}    {base:12.2e}   {dmax:12.2e}   {dmed:12.2e}   {'ok' if flag else 'DIFFERENT'}", flush=True)
dc = np.abs(B['cnt'][rel] - A['cnt'][rel]).max()
print(f" neighbour counts differ by at most {dc:.0f}", flush=True)
sA = (A['a'][kp].astype(np.float64) * g.m.to_numpy()[:n][kp, None]).sum(0)
sB = (B['a'][kp].astype(np.float64) * g.m.to_numpy()[:n][kp, None]).sum(0)
print(f" total momentum change rate (sum m a over kp particles): A {sA}, B {sB}", flush=True)
print("PASS" if ok else "FAIL", flush=True)


def tm(fn, reps=3):
    fn(); ti.sync(); t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ti.sync(); return (time.perf_counter() - t0) / reps * 1e3


def build():
    sp.nl_n[None] = 0; sp.nl_stat.fill(0); sp._nl_gather_x(); sp._nl_build(sp.nl_skin)


print(f"pieces (ms): list build {tm(build):.0f}, density pass with list {tm(lambda: sp._density(0, sp.dx, 1)):.0f}, "
      f"with cell search {tm(lambda: sp._density(0, sp.dx, 0)):.0f}, force pass with list "
      f"{tm(lambda: sp._forces(1, 0)):.0f}, with cell search {tm(lambda: sp._forces(0, 0)):.0f}", flush=True)
