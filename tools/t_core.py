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
#       FASTRAD=1 (--fast-radiation), RADRTOL (--rad-rtol), GRAV_SPLIT=1 (--grav-split particle),
#       FRESHGRAV=1 (all levels' potentials every substep), ONERUNG=1 (every particle on the
#       finest rung: tests the hierarchical kicks), GRAV_LEVELS=sum (--grav-levels sum), GRAV_STENCIL=4 (--grav-stencil 4),
#       REFINE_JEANS (cells per Jeans length that trigger a new level; run default 8).  Prints an energy ledger per big step:
#       gravity error (dEgrav + work of the gravity kicks) and the rest of dEtot
#   python tools\t_core.py NBIG
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, sys, time, glob, numpy as np
from starsim.run import Simulation

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
if _o.environ.get('EXACTROUND'):                                 # env EXACTROUND=1/0: --exact-rounding on/off
    cfg['exact_rounding'] = _o.environ['EXACTROUND'] == '1'
if _o.environ.get('GRAV_LEVELS'):                               # env GRAV_LEVELS=sum/nested
    cfg['grav_levels'] = _o.environ['GRAV_LEVELS']
if _o.environ.get('GRAV_STENCIL'):                              # env GRAV_STENCIL=2/4: --grav-stencil
    cfg['grav_stencil'] = int(_o.environ['GRAV_STENCIL'])
if _o.environ.get('REFINE_JEANS'):                              # env REFINE_JEANS: --refine-jeans (cells per Jeans length)
    cfg['refine_jeans'] = float(_o.environ['REFINE_JEANS'])
print('gravity levels:', cfg.get('grav_levels', 'nested'), ' stencil order:', cfg.get('grav_stencil', 2),
      ' refine_jeans:', cfg.get('refine_jeans', 8.0), flush=True)
print('exact rounding (directions, rescales in f64):', bool(cfg.get('exact_rounding', False)), flush=True)
if _o.environ.get('CFLX'):                       # scale cfl and ff_frac (time-integration error test)
    cfg.update(cfl=cfg['cfl'] * float(_o.environ['CFLX']), ff_frac=cfg['ff_frac'] * float(_o.environ['CFLX']))
    print(f"cfl {cfg['cfl']:g}, ff_frac {cfg['ff_frac']:g}", flush=True)
if _o.environ.get('RADEVERY'):                   # radiation solved every N substeps (run default 4)
    cfg['rad_every'] = int(_o.environ['RADEVERY']); print(f"rad_every {cfg['rad_every']}", flush=True)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
H.grav_split = _o.environ.get('GRAV_SPLIT', '0') == '1'      # env GRAV_SPLIT=1: --grav-split particle
print('gravity split by particle:', H.grav_split, flush=True)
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
if _o.environ.get('FRESHGRAV') == '1':                     # env FRESHGRAV=1: every level's potential every substep
    _grav0 = H.gravity
    H.gravity = lambda step=None, due_levels=None: _grav0()
    print("gravity: all levels recomputed every substep (test)", flush=True)
if _o.environ.get('ONERUNG') == '1':                       # env ONERUNG=1: every particle kicked every substep
    # (test of the hierarchical kicks: all particles take the finest level's rung, so a particle
    #  that changes leaf level is always kicked with the same step as its new neighbours; levels
    #  still re-solve gravity and collide on their own steps)
    import taichi as _ti

    @_ti.kernel
    def _all_rung(r: _ti.i32):
        for p in range(g.n[None]):
            if g.m[p] > 0:
                g.rung[p] = r

    def _one():
        _all_rung(int(g.s_lev.to_numpy()[:len(H.levels)].min()))
    _sr0, _rr0 = g.set_rungs, g.reassign_rungs
    g.set_rungs = lambda: (_sr0(), _one())[0]
    g.reassign_rungs = lambda tau, tz: (_rr0(tau, tz), _one())[0]
    print("kicks: every particle on the finest rung (test)", flush=True)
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
from starsim.constants import M_sun
eg_prev = getattr(sim, 'eg_remesh', 0.0); led = []
# leaf-level changes: counted at every deposit (where levels are re-assigned), inward / outward
cross = [0, 0]
_dep0 = H.deposit


def _dep_count(*a, **k):
    n0 = g.n[None]; l0 = g.lev_leaf.to_numpy()[:n0]
    out = _dep0(*a, **k)
    l1 = g.lev_leaf.to_numpy()[:n0]; ok = g.m.to_numpy()[:n0] > 0
    cross[0] += int(((l1 > l0) & ok).sum()); cross[1] += int(((l1 < l0) & ok).sum())
    return out


H.deposit = _dep_count
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
    s0 = sim.step
    dt = sim.advance(); d = sim.diagnostics()
    Rp = g.kp_Rp.to_numpy(); g.kp_Rp.from_numpy(np.zeros(5)); Ew, nkp = g.kp_energy()
    print(f"big {i} t={sim.t:.3f} dt={dt:.4f} yr substeps {sim.step-s0} wall {time.time()-t0:.0f}s "
          f"dEtot={d['Etot']-prev['Etot']:+.3e} (/|Egrav| {(d['Etot']-prev['Etot'])/abs(d['Egrav']):+.1e}) "
          f"kpfix={sim.kp_fix:+.1e} n_kp={nkp} T_c={d['T_c']:.0f} rho_c={d['rho_max']:.3e} levels={len(H.levels)}", flush=True)
    print(f"    parts / E_w: floors {Rp[0]/Ew:+.2e} edge+relax {Rp[1]/Ew:+.2e} switching {Rp[2]/Ew:+.2e}"
          f"   (PdV booked {Rp[3]/Ew:+.2e}, gravity work {Rp[4]/Ew:+.2e})", flush=True)
    # energy ledger: gravity's own balance = change of the booked Egrav (re-mesh jumps
    # removed) + kinetic energy the gravity kicks gave (kp_Rp[4], M_sun (km/s)^2);
    # everything else = dEtot - that
    egr = getattr(sim, 'eg_remesh', 0.0); dEg = d['Egrav'] - prev['Egrav'] - (egr - eg_prev); eg_prev = egr
    Wg = Rp[4] * M_sun * 1e10; Gerr = dEg + Wg; dE = d['Etot'] - prev['Etot']
    print(f"    ledger [erg]: dEgrav {dEg:+.4e} + gravity work {Wg:+.4e} = gravity error {Gerr:+.3e};"
          f"  rest {dE - Gerr:+.3e}  (dEkin {d['Ekin']-prev['Ekin']:+.3e} dEint {d['Eint']-prev['Eint']:+.3e}"
          f" dEchem {d['Echem']-prev['Echem']:+.3e} dErad {d['Erad']-prev['Erad']:+.3e})", flush=True)
    print(f"    leaf-level changes this big step: inward {cross[0]}, outward {cross[1]}", flush=True)
    _m = g.m.to_numpy()[:g.n[None]].astype(np.float64); _v = g.v.to_numpy()[:g.n[None]].astype(np.float64)
    _x = g.x.to_numpy()[:g.n[None]].astype(np.float64); _k = g.kp.to_numpy()[:g.n[None]] > 0.5
    _P = (_m[:, None] * _v).sum(0); _c = (_m[_k, None] * _x[_k]).sum(0) / max(_m[_k].sum(), 1e-300)
    print(f"    momentum |sum m v| / sum m|v| {np.linalg.norm(_P) / (_m * np.linalg.norm(_v, axis=1)).sum():.3e};"
          f"  kinetic-pressure (core) centre of mass [AU] {_c[0]:+.4f} {_c[1]:+.4f} {_c[2]:+.4f}", flush=True)
    led.append((dt, dE, Gerr, cross[0], cross[1])); cross[0] = cross[1] = 0
    prev = d
print(f"total dEtot={prev['Etot']-d0['Etot']:+.3e} over {sim.t - d0['t']:.3f} yr; end jets:", jets(), flush=True)
L = np.array(led); T = L[:, 0].sum()
print(f"leaf-level changes: inward {int(L[:,3].sum())}, outward {int(L[:,4].sum())}; "
      f"corr(gravity error, inward) {np.corrcoef(L[:,2], L[:,3])[0,1] if len(L) > 2 else float('nan'):+.2f}", flush=True)
print(f"ledger totals: dEtot {L[:,1].sum():+.3e} = gravity error {L[:,2].sum():+.3e} + rest {L[:,1].sum()-L[:,2].sum():+.3e} erg "
      f"over {T:.3f} yr ({L[:,1].sum()/T:+.2e} = {L[:,2].sum()/T:+.2e} + {(L[:,1].sum()-L[:,2].sum())/T:+.2e} erg/yr)", flush=True)
