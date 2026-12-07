# Energy ledger by stage, from a checkpoint (kinetic-pressure SPH run in the core phase).
# Every stage of advance() that can change energy is wrapped; around each call the
# non-gravitational part of Etot (bulk + random kinetic, internal, chemical, radiation,
# and the tallies Etot adds back) is summed on the device, and the change minus the
# work of the gravity kicks in that call (kp_Rp[4], mean-velocity work) is booked to the
# stage.  Gravity's own balance (dEgrav + gravity work, re-mesh removed) is printed
# separately, as in t_core.py.  Each stage should book ~0, except the kicks (whose
# pressure floors / interface terms go to kp_R) and the correction _kp_energy_fix
# (which returns kp_R), which should cancel.
#   env CKPT_RUN, CKPT_FILE, STARSIM_ARCH=cuda, SPH_NLIST=1, FASTRAD=1, RADRTOL, GRAV_SPLIT=1,
#   COMPDRIFT=1 (--compensated-drift on)
#   python tools\t_estage.py NBIG
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')
import json, sys, time, glob, numpy as np
import taichi as ti
from starsim.run import Simulation
from starsim.constants import M_sun

run = _o.environ.get('CKPT_RUN', 'runs/be_500k_sph2_keep')
cfg = json.load(open(_o.path.join(run, 'config.json'))); cfg.update(arch=ARCH, profile=False)
if _o.environ.get('EXACTROUND'):                                 # env EXACTROUND=1/0: --exact-rounding on/off
    cfg['exact_rounding'] = _o.environ['EXACTROUND'] == '1'
print('exact rounding (directions, rescales in f64):', bool(cfg.get('exact_rounding', False)), flush=True)
ck = _o.environ.get('CKPT_FILE') or sorted(glob.glob(_o.path.join(run, 'checkpoints', 'ckpt_*.npz')))[-1]
print("checkpoint", ck, flush=True)
sim = Simulation(cfg, state=dict(np.load(ck))); H = sim.H; g = sim.gas
H.grav_split = _o.environ.get('GRAV_SPLIT', '0') == '1'
# --- as run.py main()
H.safe_mode = True
kr = float(cfg['kp_rho'])
H.kp_on = True; H.kp_rho_on = kr; H.kp_rho_off = kr / 3.0; H.kp_relax = float(cfg.get('kp_relax', 3.0))
g.kp_lev[None] = 0
ks = float(cfg.get('kp_split', 0.0) or 0.0); g.kp_msplit[None] = ks * float(sim.m0) if ks > 0 else 0.0
H.kp_scheme = {'mesh': 0, 'mesh-checked': 1, 'sph': 2}[cfg['kp_method']]; H.kp_ngb = int(cfg.get('kp_ngb', 64))
H.sph_nlist = _o.environ.get('SPH_NLIST', '0') == '1'
H.sph_relax = int(cfg.get('sph_relax', 3))
H.fast_radiation = _o.environ.get('FASTRAD', '0') == '1'
if _o.environ.get('RADRTOL'):
    from starsim import grid as _gm
    _gm.Mesh.rtol = float(_o.environ['RADRTOL'])
print(f"settings: cfl {cfg['cfl']} nlist {H.sph_nlist} fastrad {H.fast_radiation} split {H.grav_split}", flush=True)
H.deposit(); H.gravity()
R_, off = H.random_lattice()
for l in H.levels:
    l.particle_locals(R_, off, H.M)
sim._locals_ok = True
H.kp_setup(); H.kp_forces()

EU = M_sun * 1e10                     # M_sun (km/s)^2 -> erg
eD, eI = float(g.eD), float(g.eI)


@ti.kernel
def _e_gas(eD: ti.f64, eI: ti.f64) -> ti.f64:
    s = ti.cast(0.0, ti.f64)
    for p in range(g.n[None]):
        m = ti.cast(g.m[p], ti.f64)
        if m > 0:
            v = g.v[p]; w = g.w[p]
            f2 = ti.cast(g.f2[p], ti.f64); fi = ti.cast(g.fi[p], ti.f64)
            s += m * (0.5 * ti.cast(v.dot(v) + w.dot(w), ti.f64) + ti.cast(g.e[p], ti.f64)
                      + eD * (1.0 - f2 - fi) + (eD + eI) * fi)
    return s


def e_ng():
    """non-gravitational part of Etot [erg] (as diagnostics(), without Egrav and eg_remesh)"""
    tal = H.tally()
    return _e_gas(eD, eI) * EU + H.radiation_energy() + tal[1] + tal[2] + tal[5] - tal[0] - tal[6]


# check the device sum against diagnostics() once
d = sim.diagnostics()
ref = d['Etot'] - d['Egrav'] + getattr(sim, 'eg_remesh', 0.0)
print(f"check: e_ng {e_ng():.8e} vs diagnostics {ref:.8e} erg", flush=True)

book = {}


def wrap(obj, name, label):
    f = getattr(obj, name)

    def w(*a, **k):
        e0 = e_ng(); wg0 = float(g.kp_Rp[4]); r0 = float(g.kp_R[None])
        out = f(*a, **k)
        de = e_ng() - e0; wg = (float(g.kp_Rp[4]) - wg0) * EU; dr = (float(g.kp_R[None]) - r0) * EU
        b = book.setdefault(label, [0.0, 0.0, 0.0, 0]); b[0] += de - wg; b[1] += wg; b[2] += dr; b[3] += 1
        return out
    setattr(obj, name, w)


for l in H.levels:
    wrap(l, 'kick_rung', 'kicks (gravity + pressure)')
wrap(H.root, 'drift', 'drift (+ escapes)')
H.compensated_drift = _o.environ.get('COMPDRIFT', '0') == '1'   # env COMPDRIFT=1: --compensated-drift on
wrap(H.root, 'drift_c', 'drift (+ escapes)')
print('compensated drift:', H.compensated_drift, flush=True)
wrap(g, 'kp_switch', 'kinetic-pressure switch')
wrap(g, 'kp_switch_fix', 'switch energy fix')
wrap(g, 'collide_pairs', 'DSMC collisions')
wrap(g, 'kp_collide', 'kp collisions')
wrap(sim, '_split', 'splitting')
wrap(H, 'thermal_levels', 'heating/cooling')
wrap(H, 'radiation', 'radiation')
wrap(sim, '_kp_energy_fix', 'kp energy correction')
wrap(sim, '_after_step', 'after step (refine/recenter/compact)')
wrap(H, 'kp_forces', 'kp_forces (should be 0)')
wrap(H, 'deposit', 'deposit (should be 0)')

nb = int(sys.argv[1]) if len(sys.argv) > 1 else 1
d0 = sim.diagnostics(); prev = d0; t0 = time.time()
egp = getattr(sim, 'eg_remesh', 0.0); g.kp_Rp.from_numpy(np.zeros(5))
G_tot = 0.0
for i in range(nb):
    wg_b = float(g.kp_Rp[4])
    dt = sim.advance(); d = sim.diagnostics()
    egr = getattr(sim, 'eg_remesh', 0.0)
    dEg = d['Egrav'] - prev['Egrav'] - (egr - egp); egp = egr
    Wg = (float(g.kp_Rp[4]) - wg_b) * EU; G_tot += dEg + Wg
    print(f"big {i} dt {dt:.4f} yr wall {time.time()-t0:.0f}s dEtot {d['Etot']-prev['Etot']:+.3e}  gravity error {dEg + Wg:+.3e}"
          f"  T_c {d['T_c']:.0f} rho_c {d['rho_max']:.3e}", flush=True)
    prev = d
T = sim.t - d0['t']; dE = prev['Etot'] - d0['Etot']
print(f"\nover {T:.3f} yr: dEtot {dE:+.4e} erg; gravity error {G_tot:+.4e}; sum of stages below should be the rest {dE - G_tot:+.4e}")
print(f"{'stage':40s} {'calls':>7s} {'dE_nongrav - W_grav':>20s} {'per yr':>11s}  {'W_grav':>11s}  {'kp_R booked':>11s}")
S = 0.0
for k, (a, wg, dr, n) in sorted(book.items(), key=lambda kv: kv[1][0]):
    S += a
    print(f"{k:40s} {n:7d} {a:+20.4e} {a/T:+11.3e}  {wg:+11.3e}  {dr:+11.3e}")
print(f"{'sum':40s} {'':7s} {S:+20.4e} {S/T:+11.3e}", flush=True)
cf = g.coll_fix.to_numpy() * EU
print(f"DSMC pair-energy guard (--exact-rounding): returned {cf[0]:+.4e} erg, sum of |corrections| {cf[1]:.4e} erg "
      f"(0 without the flag)", flush=True)
