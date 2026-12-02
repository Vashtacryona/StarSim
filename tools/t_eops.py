import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import json, numpy as np, time, collections
from starsim.run import Simulation
cfg=json.load(open(_o.path.join(_o.environ.get('CKPT_RUN','runs/kpgpu'),'config.json'))); cfg.update(arch=ARCH, profile=False)
st=dict(np.load(_o.environ.get('CKPT_FILE', _o.path.join(_o.environ.get('CKPT_RUN','runs/kpgpu'),'checkpoints','ckpt_00018448.npz'))))
sim=Simulation(cfg,state=st); H=sim.H; g=sim.gas
H.fast_radiation=True
H.kp_on=True; H.kp_rho_on=1e-13; H.kp_rho_off=1e-13/3; H.kp_relax=3.0
g.kp_lev[None]=0; g.kp_msplit[None]=0.0625*float(sim.m0); sim._locals_ok=False
H.deposit(); H.gravity()
MS=1.989e33
def eacc():
    s=g.get_state(); w=s['m']>0; m=s['m'][w].astype(float)*MS
    v=s['v'][w].astype(float); ww=s['w'][w].astype(float); e=s['e'][w].astype(float)
    f2=s['f2'][w]; fi=s['fi'][w]; ch=g.eD*(1-f2-fi)+(g.eD+g.eI)*fi
    Ep=(m*(0.5*(v**2).sum(1)+0.5*(ww**2).sum(1)+e+ch)).sum()*1e10
    tal=H.tally()
    return Ep + H.radiation_energy() + tal[1]+tal[2]+tal[5]-tal[0]-tal[6] + float(g.kp_R[None])*MS*1e10
acc=collections.defaultdict(float); cnt=collections.Counter()
def wrap(obj,name,label):
    f=getattr(obj,name)
    def w(*a,**k):
        e0=eacc(); r=f(*a,**k); acc[label]+=eacc()-e0; cnt[label]+=1; return r
    setattr(obj,name,w)
for nm in ('collide_levels','thermal_levels','radiation','spread_dust_emission','deposit'):
    if hasattr(H,nm): wrap(H,nm,nm)
for nm in ('_split','_kp_energy_fix'):
    wrap(sim,nm,nm)
for k,l in enumerate(H.levels):
    wrap(l,'kick_rung','kicks (incl. gravity work)')
t0=time.time(); sim.advance()
print("unaccounted energy change per operation over one big step [erg]:")
for k,v in acc.items(): print(f"  {k:32s} {v:+.3e}  (calls {cnt[k]})")
print("wall",time.time()-t0)
