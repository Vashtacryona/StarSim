import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import json, numpy as np, time, sys
from starsim.run import Simulation
cfg=json.load(open(_o.path.join(_o.environ.get('CKPT_RUN','runs/kpgpu'),'config.json'))); cfg.update(arch=ARCH, profile=False)
import os
if os.environ.get('CFLX'): cfg.update(cfl=cfg['cfl']*float(os.environ['CFLX']), ff_frac=cfg['ff_frac']*float(os.environ['CFLX']))
st=dict(np.load(_o.environ.get('CKPT_FILE', _o.path.join(_o.environ.get('CKPT_RUN','runs/kpgpu'),'checkpoints','ckpt_00018448.npz'))))
sim=Simulation(cfg,state=st); H=sim.H; g=sim.gas
H.fast_radiation=True
H.kp_on=not __import__('os').environ.get('KPOFF'); H.kp_rho_on=1e-13; H.kp_rho_off=1e-13/3; H.kp_relax=3.0
g.kp_lev[None]=0; g.kp_msplit[None]=0.0625*float(sim.m0); sim._locals_ok=False
H.deposit(); H.gravity()
if not H.kp_on:
    vv=g.v.to_numpy(); ww=g.w.to_numpy(); vv+=ww; g.v.from_numpy(vv); g.w.from_numpy(0*ww); g.kp.from_numpy(0*g.kp.to_numpy())
import os
if os.environ.get('NOFIX'):
    def nofix():
        g.kp_R[None]=0.0; sim.kp_fix=0.0
    sim._kp_energy_fix=nofix
def comp():
    d=sim.diagnostics(); s=g.get_state(); w=s['m']>0; Mg=s['m'][w].astype(float)*1.989e33
    v=s['v'][w].astype(float)*1e5; ww=s['w'][w].astype(float)*1e5
    d['Ev']=0.5*(Mg*(v**2).sum(1)).sum(); d['Ew']=0.5*(Mg*(ww**2).sum(1)).sum()
    d['rem']=getattr(sim,'eg_remesh',0.0); return d
keys=['Etot','Ev','Ew','Eint','Echem','Egrav','Erad','line_out','rad_out','mass_out_E','CR_in','clamp','rem']
d0=comp(); print('start', {k:f"{d0[k]:.4e}" for k in keys}, flush=True)
prev=d0; t0=time.time()
for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 3):
    g.kp_Rp.from_numpy(np.zeros(3)); dt=sim.advance(); d=comp(); Rp=g.kp_Rp.to_numpy()*1.989e33*1e10
    print(f"big step {i} dt={dt:.3f} yr wall={time.time()-t0:.0f}s kpfix={getattr(sim,'kp_fix',0):+.2e} R parts kick/relax/switch [erg]={Rp[0]:+.2e} {Rp[1]:+.2e} {Rp[2]:+.2e}  " + " ".join(f"d{k}={(d[k]-prev[k]):+.2e}" for k in keys), flush=True)
    prev=d
