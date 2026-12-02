# first-core formation from be3 (rho_c ~4e-12): central T(rho) track vs the reference
# modes: base | lc (low-conduction collisions); env JP = jeans_particles, CAPF
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import json,numpy as np,sys,time,os
mode=sys.argv[1]; wall=float(sys.argv[2])
from starsim.run import Simulation
cfg=json.load(open('runs/be3/config.json')); cfg.update(split=True,profile=False)
import os
if os.environ.get('REFJ'): cfg.update(refine_jeans=float(os.environ['REFJ']))
if os.environ.get('JP'): cfg.update(jeans_particles=float(os.environ['JP']))
if os.environ.get('SF'): cfg.update(split_factor=float(os.environ['SF']))
if os.environ.get('JP'): cfg.update(jeans_particles=float(os.environ['JP']))
if os.environ.get('SF'): cfg.update(split_factor=float(os.environ['SF']))
st=dict(np.load('runs/be3/checkpoints/ckpt_00004005.npz'))
sim=Simulation(cfg,state=st); H=sim.H; g=sim.gas; H.deposit(); H.gravity(); H.fast_radiation=True
if 'kp' in mode:
    H.kp_on=True; H.kp_rho_on=float(os.environ.get('KPRHO','1e-13')); H.kp_rho_off=H.kp_rho_on/3; H.kp_relax=float(os.environ.get('KPRELAX','3'))
    sim._locals_ok=False; g.kp_lev[None]=int(os.environ.get('KPLEV','1')); g.kp_msplit[None]=float(os.environ.get('KPMS','0'))*sim.m0
if 'lc' in mode:
    g.coll_f[None]=float(os.environ.get('CAPF','2.0')); g.nn_pair=True
ts=sim.t; t0=time.time(); d0=sim.diagnostics(); last=0
while time.time()-t0<wall:
    sim.advance()
    if time.time()-last>45:
        last=time.time(); d=sim.diagnostics(); ref=8*(1+(d['rho_max']/1e-13)**0.4)
        print(f"{mode} t={sim.t-ts:7.2f} rho_c={d['rho_max']:.2e} T_c={d['T_c']:6.1f} T/ref={d['T_c']/ref:.2f} lev={len(H.levels)} n={g.n[None]} fcM={d['fc_M']:.2e} dE/|Eg|={(d['Etot']-d0['Etot'])/abs(d0['Egrav']):+.1e} wall={time.time()-t0:.0f}"+(f" nkp={getattr(sim,'n_kp',0)} fix={getattr(sim,'kp_fix',0):+.1e}" if H.kp_on else ""),flush=True)
