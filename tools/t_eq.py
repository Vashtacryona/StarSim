# SPH kinetic pressure + gravity, no energy sources or sinks (no lines, no cosmic rays, no dust coupling):
# Etot should be constant.   env KP_OLD_DKX=1 for the old kick bookkeeping.   python t_eq.py NBIG
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import json, sys, os, numpy as np
import starsim.grid as gm
_o=gm.Mesh.__init__
def _i(self,*a,**k):
    k['line_alpha']=0.0; k['zeta_cr']=0.0; _o(self,*a,**k); self.gd_scale=0.0
gm.Mesh.__init__=_i
from starsim.run import Simulation
cfg={'preset': 'bonnor_ebert', 'preset_args': {}, 'particles': 20000, 'grid': 32, 'box_AU': 29557.634969251132, 'arch': 'cpu', 'sigma': 2e-15, 'z_rot': 5.0, 'Z': 0.02, 'zeta_cr': 3e-17, 'radiation': False, 'cfl': 0.15, 'ff_frac': 0.01, 'snap_dlogrho': 0.05, 'snap_dt_ff': 0.02, 'snap_wall_min': 10, 'ckpt_min': 20.0, 'max_hours': 12.0, 'seed': 0, 'jeans_cells': 4.0, 'T_bg': 2.725, 'max_levels': 12, 'refine_jeans': 8.0, 'n_min': 8, 'profile': False, 'rad_fp64': False, 'rad_every': 4, 'rad_solver': 'jacobi', 'hts': True, 'max_rung': 6, 'split': True, 'split_factor': 3.0, 'jeans_particles': 1000.0, 'max_split': 256.0, 'coll_f': 0.0, 'kp_rho': 1e-21, 'kp_split': 0.0, 'kp_method': 'sph', 'kp_ngb': 64}; cfg['arch']=ARCH; cfg.update(radiation=False, zeta_cr=0.0, particles=int(os.environ.get('NP','20000')))
sim=Simulation(cfg); H=sim.H; g=sim.gas
KR=float(os.environ.get('KR','1e-21')); H.kp_on=True; H.kp_rho_on=KR; H.kp_rho_off=KR/3; g.kp_lev[None]=0; H.kp_scheme=2; H.kp_ngb=64; sim._locals_ok=False
H.deposit(); H.gravity(); d0=sim.diagnostics(); E0=d0['Etot']; print("start Etot", E0, flush=True)
for i in range(int(sys.argv[1])):
    sim.advance(); d=sim.diagnostics()
    if i%5==4:
        Rp=g.kp_Rp.to_numpy(); g.kp_Rp.from_numpy(np.zeros(5)); sw=getattr(g,'kp_sw_last',(0,0))
        print(f"   R parts: floors {Rp[0]:+.2e} interface {Rp[1]:+.2e} switching {Rp[2]:+.2e}  last switch-on dE/E_new {sw[0]/sw[1] if sw[1]>0 else 0:+.2f}", flush=True)
    if i%5==4: print(f"big {i} t={sim.t:.0f} Etot={d['Etot']:.5e} dE/|Egrav|={(d['Etot']-E0)/abs(d['Egrav']):+.2e} n_kp={getattr(sim,'n_kp',0)} kpfix={getattr(sim,'kp_fix',0):+.1e} rho_c={d['rho_max']:.2e}", flush=True)
