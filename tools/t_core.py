# From a checkpoint of a run in the first-core phase (SPH kinetic pressure):
#  1. viscous heating vs P dV heating by radius (forces evaluated twice on the same
#     state: Monaghan alpha/beta as in the run, then alpha = beta = 0; the difference
#     of the heating rates is the viscous part)
#  2. axis-jet measure (as tools/t_jets.py)
#  3. NBIG big steps: change of Etot, Egrav, global correction and its parts kp_Rp
#     (0 floors of kinetic-pressure particles, 1 edge particles + relaxation,
#      2 switching, 3 P dV heating booked, 4 gravity work) per big step
# Setup of the kinetic-pressure mode copied from run.py main().
#   env CKPT_RUN (folder with config.json), CKPT_FILE, STARSIM_ARCH=cuda, CFLX (scales cfl, ff_frac),
#       SPH_NLIST=1 (--sph-nlist on), RADEVERY (radiation every N substeps),
#       FASTRAD=1 (--fast-radiation), RADRTOL (--rad-rtol)
#   python tools\t_core.py NBIG
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, sys, time, glob, numpy as np
from starsim.run import Simulation

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
if _o.environ.get('CFLX'):                       # scale cfl and ff_frac (time-integration error test)
    cfg.update(cfl=cfg['cfl'] * float(_o.environ['CFLX']), ff_frac=cfg['ff_frac'] * float(_o.environ['CFLX']))
    print(f"cfl {cfg['cfl']:g}, ff_frac {cfg['ff_frac']:g}", flush=True)
if _o.environ.get('RADEVERY'):                   # radiation solved every N substeps (run default 4)
    cfg['rad_every'] = int(_o.environ['RADEVERY']); print(f"rad_every {cfg['rad_every']}", flush=True)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
# --- as run.py main()
sim.H.safe_mode = True
kr = float(cfg['kp_rho'])
H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
g.kp_lev[None] = 0
ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[cfg['kp_method']]; H.kp_ngb = int(cfg.get('kp_ngb', 64))
assert H.kp_scheme == 2, "t_core.py is for --kp-method sph"
H.sph_nlist = _o.environ.get('SPH_NLIST', '0') == '1'      # env SPH_NLIST=1: --sph-nlist on
H.sph_relax = int(_o.environ.get('SPH_RELAX', '3'))        # env SPH_RELAX: --sph-relax N
H.fast_radiation = _o.environ.get('FASTRAD', '0') == '1'    # env FASTRAD=1: --fast-radiation
if _o.environ.get('RADRTOL'):                               # env RADRTOL: --rad-rtol
    from starsim import grid as _gm
    _gm.Mesh.rtol = float(_o.environ['RADRTOL'])
print("fast radiation:", H.fast_radiation, " radiation tolerance:", _o.environ.get('RADRTOL', '1e-3'), flush=True)
print("SPH neighbour list:", H.sph_nlist, " relax passes:", H.sph_relax, flush=True)
# --- what advance() does before its first step (particle locals, kinetic-pressure set-up)
H.deposit(); H.gravity()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
sim._locals_ok = True
H.kp_setup(); H.kp_forces()


def centre(x, m):
    c = np.median(x, axis=0)
    for _ in range(6):
        Rr = np.linalg.norm(x - c, axis=1); sl = np.argsort(Rr)[:3000]; c = np.average(x[sl], axis=0, weights=m[sl])
    return c


def jets():
    s = g.get_state(); ok = s['m'] > 0; x = s['x'][ok].astype(float); v = s['v'][ok].astype(float); m = s['m'][ok].astype(float)
    d = x - centre(x, m); Rr = np.linalg.norm(d, axis=1) + 1e-9; nh = d / Rr[:, None]; amax = np.abs(nh).max(1); vr = (v * nh).sum(1)
    out = []
    for r0, r1 in [(0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16)]:
        sel = (Rr > r0) & (Rr < r1); ax = sel & (amax > 0.966); dg = sel & (amax < 0.65)
        if ax.sum() < 5 or dg.sum() < 5:
            continue
        out.append(f"{r0}-{r1}AU: axis mass x{m[ax].sum()/m[sel].sum()/0.102:.2f} "
                   f"vr {np.average(vr[ax],weights=m[ax]):+.2f}/{np.average(vr[dg],weights=m[dg]):+.2f} km/s")
    return " | ".join(out)


# --- 1. viscous heating
s = g.get_state(); ok = s['m'] > 0
kp = (g.kp.to_numpy()[:len(ok)] > 0.5) & ok
e1 = g.ekp.to_numpy()[:len(ok)].astype(float)
a0, b0 = H.sph.alpha, H.sph.beta
H.sph.alpha, H.sph.beta = 0.0, 0.0
H.kp_forces(); e0 = g.ekp.to_numpy()[:len(ok)].astype(float)
H.sph.alpha, H.sph.beta = a0, b0
H.kp_forces()                                   # restore the run's forces before stepping
x = s['x'].astype(float); m = s['m'].astype(float)
Rr = np.linalg.norm(x - centre(x[ok], m[ok]), axis=1)
visc = e1 - e0
print(f"kinetic-pressure particles {kp.sum()}; viscous heating rate negative anywhere: {(visc[kp] < -1e-6*np.abs(e0[kp]).max()).sum()}")
print(" radius AU     n_kp   sum m*visc     sum m*PdV      sum m*|PdV|   visc/|PdV|")
for r0, r1 in [(0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 10), (10, 30)]:
    sel = kp & (Rr >= r0) & (Rr < r1)
    if sel.sum() == 0:
        continue
    V = (m[sel] * visc[sel]).sum(); P = (m[sel] * e0[sel]).sum(); A = (m[sel] * np.abs(e0[sel])).sum()
    print(f" {r0:4.1f}-{r1:4.1f}  {sel.sum():7d}  {V:+.3e}  {P:+.3e}  {A:.3e}  {V/A if A > 0 else 0:.3f}")
print("start jets:", jets(), flush=True)

# --- 3. big steps
d0 = sim.diagnostics(); prev = d0; g.kp_Rp.from_numpy(np.zeros(5)); t0 = time.time()
print(f"start Etot={d0['Etot']:.5e} Egrav={d0['Egrav']:.4e} T_c={d0['T_c']:.0f} rho_c={d0['rho_max']:.3e}", flush=True)
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
    s0 = sim.step
    dt = sim.advance(); d = sim.diagnostics()
    Rp = g.kp_Rp.to_numpy(); g.kp_Rp.from_numpy(np.zeros(5)); Ew, nkp = g.kp_energy()
    print(f"big {i} t={sim.t:.3f} dt={dt:.4f} yr substeps {sim.step-s0} wall {time.time()-t0:.0f}s "
          f"dEtot={d['Etot']-prev['Etot']:+.3e} (/|Egrav| {(d['Etot']-prev['Etot'])/abs(d['Egrav']):+.1e}) "
          f"kpfix={sim.kp_fix:+.1e} n_kp={nkp} T_c={d['T_c']:.0f} rho_c={d['rho_max']:.3e}", flush=True)
    print(f"    parts / E_w: floors {Rp[0]/Ew:+.2e} edge+relax {Rp[1]/Ew:+.2e} switching {Rp[2]/Ew:+.2e}"
          f"   (PdV booked {Rp[3]/Ew:+.2e}, gravity work {Rp[4]/Ew:+.2e})", flush=True)
    prev = d
print(f"total dEtot={prev['Etot']-d0['Etot']:+.3e} over {sim.t - d0['t']:.3f} yr; end jets:", jets(), flush=True)
