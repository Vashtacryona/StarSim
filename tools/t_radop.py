# Packed radiation solver (radpack.py) vs the default composite solve, piece by piece on
# one state: right-hand side, diagonal, matrix-vector product, and the CG reductions
# (dot products, max relative residual) against numpy.  Finds which piece differs.
#   python tools\t_radop.py      env CKPT_RUN, CKPT_FILE, STARSIM_ARCH=cuda
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, glob, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim.constants import yr, c
from starsim import grid as _g
from starsim.radpack import PackedSolver

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H
H.deposit()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
H.deposit()
dts = H.level_timesteps(cfg['cfl'], cfg['ff_frac'])
dt_s = cfg.get('rad_every', 4) * float(np.nanmin(dts)) * yr
H.radiation(dt_s)                                  # sets k_thick, bc_vac, fields (default solver)
levs = H.levels[H.k_thick:]
for l in levs:
    l.ensure_cg()
nl = len(levs); N = H.N
ref = levs[0].dx_cm; sc = [l.dx_cm / ref for l in levs]
kD = dt_s / ref ** 2; kvac = dt_s * 0.5 * c / ref
lops = [ti.Vector(p.lo_np.astype(np.float32).tolist()) for p in levs]
print(f"thick levels {H.k_thick}..{len(H.levels)-1} ({nl}), N {N}, RAD_FP {_g.RAD_FP}", flush=True)
for l in levs:
    l.fld_setup(dt_s, 0)
for j, l in enumerate(levs):
    l.c_rhs(sc[j], 1 if j == 0 else 0, kvac)
    l.c_init()
unc = [l.covered.to_numpy() == 0 for l in levs]


def dmatvec(xn, on, diag_only=0):
    for j, l in enumerate(levs):
        l.c_matvec(getattr(l, xn), getattr(l, on), dt_s, sc[j], 1 if j == 0 else 0, kD, kvac, diag_only)
    for j in range(1, nl):
        l = levs[j]; p = levs[j - 1]
        l.c_interface(getattr(l, xn), getattr(l, on), getattr(p, xn), getattr(p, on), p.Dc, p.N, p.dx,
                      lops[j - 1], sc[j], sc[j - 1], kD, diag_only)


dmatvec("cg_x", "diag", 1)
dmatvec("cg_x", "cg_Ap")
D_diag = [l.diag.to_numpy() for l in levs]; D_Ap = [l.cg_Ap.to_numpy() for l in levs]
D_rhs = [l.rhs.to_numpy() for l in levs]; D_x = [l.cg_x.to_numpy() for l in levs]

ps = PackedSolver(N, max(H.max_levels, nl), _g.RAD_FP)
for j, l in enumerate(levs):
    ps.pack(j, l, dt_s, sc[j], 1 if j == 0 else 0, kD, kvac, 1)
ps.nif[None] = 0
for j in range(1, nl):
    ps.pack_interface(j, levs[j], levs[j - 1], lops[j - 1], sc[j], sc[j - 1], kD)
ps.make_diag(nl)
ps.matvec(ps.x, ps.Ap, nl)
P = {k: getattr(ps, k).to_numpy()[:nl] for k in ('x', 'rhs', 'diag', 'Ap', 'mask')}
print(f"interface couplings: {int(ps.nif[None])}", flush=True)


def cmp(name, Dl, Pa):
    worst = 0.0
    for j in range(nl):
        u = unc[j]
        a = Dl[j][u].astype(np.float64); b = Pa[j][u].astype(np.float64)
        sc_ = max(np.abs(a).max(), 1e-300)
        d = np.abs(a - b) / sc_
        worst = max(worst, d.max())
        if d.max() > 1e-5:
            k = np.argmax(d); idx = np.argwhere(u)[k]
            print(f"   {name} level {j}: max diff {d.max():.2e} of the level's max, at cell {tuple(idx)} "
                  f"default {a[k]:.4e} packed {b[k]:.4e}", flush=True)
    print(f" {name:5s}: worst relative difference {worst:.2e}", flush=True)


mask_ok = all(((P['mask'][j] == 1) == unc[j]).all() for j in range(nl))
print(f" mask matches uncovered cells: {mask_ok}", flush=True)
cmp("x", D_x, P['x']); cmp("rhs", D_rhs, P['rhs']); cmp("diag", D_diag, P['diag']); cmp("A x", D_Ap, P['Ap'])

# reductions: residual/preconditioner dot product and max relative residual, packed kernels vs numpy
ps.resid_precond(nl, 1)
r = ps.r.to_numpy()[:nl].astype(np.float64); z = ps.z.to_numpy()[:nl].astype(np.float64)
rz_np = (r * z).sum(); rz_ti = float(ps.S[0])
Ef = levs[0].Efloor()
ps.rel(nl, Ef)
dg = ps.diag.to_numpy()[:nl].astype(np.float64); xx = ps.x.to_numpy()[:nl].astype(np.float64)
rel_np = (np.abs(r) / np.maximum(dg * np.maximum(np.abs(xx), Ef), 1e-37)).max()
print(f" r.z   : kernel {rz_ti:.6e}  numpy {rz_np:.6e}  ratio {rz_ti / rz_np:.6f}", flush=True)
print(f" maxrel: kernel {float(ps.S[3]):.6e}  numpy {rel_np:.6e}", flush=True)
ps.matvec(ps.p, ps.Ap, nl); ps.dot_pAp(nl)
p_ = ps.p.to_numpy()[:nl].astype(np.float64); Ap_ = ps.Ap.to_numpy()[:nl].astype(np.float64)
print(f" p.Ap  : kernel {float(ps.S[1]):.6e}  numpy {(p_ * Ap_).sum():.6e}", flush=True)
ps.update(nl)
r2 = ps.r.to_numpy()[:nl].astype(np.float64); z2 = ps.z.to_numpy()[:nl].astype(np.float64)
print(f" r.z new: kernel {float(ps.S[2]):.6e}  numpy {(r2 * z2).sum():.6e}", flush=True)
