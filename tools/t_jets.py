# From the user's checkpoint (kpgpu, step 18448): energy per big step and the axis jets,
# for the mesh and the SPH kinetic pressure.   python t_jets.py NSTEPS   env KPM=mesh|sph
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import json, numpy as np, time, sys, os
from starsim.run import Simulation
cfg=json.load(open(_o.path.join(_o.environ.get('CKPT_RUN','runs/kpgpu'),'config.json'))); cfg.update(arch=ARCH, profile=False)
if os.environ.get('CFLX'): cfg.update(cfl=cfg['cfl']*float(os.environ['CFLX']), ff_frac=cfg['ff_frac']*float(os.environ['CFLX']))
st=dict(np.load(_o.environ.get('CKPT_FILE', _o.path.join(_o.environ.get('CKPT_RUN','runs/kpgpu'),'checkpoints','ckpt_00018448.npz'))))
sim=Simulation(cfg,state=st); H=sim.H; g=sim.gas
H.fast_radiation=True
H.kp_on=True; H.kp_rho_on=1e-13; H.kp_rho_off=1e-13/3; H.kp_relax=3.0
g.kp_lev[None]=0; g.kp_msplit[None]=0.0625*float(sim.m0); sim._locals_ok=False
H.kp_scheme={'mesh':0,'sph':2}[os.environ.get('KPM','mesh')]; H.kp_ngb=int(os.environ.get('NGB','64'))
_kf=H.kp_forces; _n=[0,time.time()]
def _kpf(*a,**k):
    _n[0]+=1
    if _n[0]%100==0: print(f"   substep {_n[0]} t={sim.t:.4f} wall={time.time()-_n[1]:.0f}s", flush=True)
    return _kf(*a,**k)
H.kp_forces=_kpf
def jets():
    s=g.get_state(); ok=s['m']>0; x=s['x'][ok].astype(float); v=s['v'][ok].astype(float); m=s['m'][ok].astype(float)
    c=np.median(x,axis=0)
    for it in range(6):
        R=np.linalg.norm(x-c,axis=1); sl=np.argsort(R)[:3000]; c=np.average(x[sl],axis=0,weights=m[sl])
    d=x-c; R=np.linalg.norm(d,axis=1)+1e-9; nh=d/R[:,None]; amax=np.abs(nh).max(1); vr=(v*nh).sum(1)
    out=[]
    for r0,r1 in [(1,2),(2,4),(4,8),(8,16)]:
        sel=(R>r0)&(R<r1); ax=sel&(amax>0.966); dg=sel&(amax<0.65)
        out.append(f"{r0}-{r1}AU: axis mass x{m[ax].sum()/m[sel].sum()/0.102:.2f} vr {np.average(vr[ax],weights=m[ax]):+.2f}/{np.average(vr[dg],weights=m[dg]):+.2f}")
    return " | ".join(out)
d0=sim.diagnostics(); print("start", f"Etot={d0['Etot']:.4e}", jets(), flush=True)
prev=d0; t0=time.time()
for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 3):
    dt=sim.advance(); d=sim.diagnostics()
    extra=f" sph {H.sph.stats()}" if getattr(H,'sph',None) is not None else ""
    print(f"big step {i} t={sim.t:.2f} dt={dt:.3f} yr wall={time.time()-t0:.0f}s dEtot={d['Etot']-prev['Etot']:+.3e} (vs Egrav {d['Egrav']:.3e}) kpfix={getattr(sim,'kp_fix',0):+.1e} n_kp={getattr(sim,'n_kp',0)} T_c={d['T_c']:.0f} rho_max={d['rho_max']:.2e}{extra}", flush=True)
    if i%2==1: print("   ", jets(), flush=True)
    prev=d
