import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import json,numpy as np,os,time
from starsim.run import Simulation
cfg=json.load(open('runs/be3/config.json')); cfg.update(split=True,profile=False)
import os
if os.environ.get('REFJ'): cfg.update(refine_jeans=float(os.environ['REFJ']))
if os.environ.get('JP'): cfg.update(jeans_particles=float(os.environ['JP']))
if os.environ.get('SF'): cfg.update(split_factor=float(os.environ['SF']))
st=dict(np.load('runs/be3/checkpoints/ckpt_00004005.npz'))
sim=Simulation(cfg,state=st); H=sim.H; g=sim.gas; H.deposit(); H.gravity(); H.fast_radiation=True
H.kp_on=True; H.kp_rho_on=1e-13; H.kp_rho_off=3e-14; H.kp_relax=3.0; sim._locals_ok=False; g.kp_lev[None]=int(os.environ.get('KPLEV','1'))
t0=time.time()
while sim.t-237140.4<float(os.environ.get('TT','30')): sim.advance()
d=sim.diagnostics(); print('rho_c',d['rho_max'],'T_c',d['T_c'])
n=g.n[None]; kp=g.kp.to_numpy()[:n]>0.5; x=g.x.to_numpy()[:n].astype(float)
ak=g.akp.to_numpy()[:n].astype(float)*0.2109**2      # AU/yr^2
ls=g.lev_stat.to_numpy()[:n]; ll=g.lev_leaf.to_numpy()[:n]
# gravity acceleration at particles from their leaf level
ga=np.zeros((n,3))
for k,l in enumerate(H.levels):
    acc=l.acc.to_numpy(); lo=np.array(l.lo_f[None]); N=l.N
    w=(ll==k)
    u=(x[w]-lo)/l.dx-0.5; b=np.floor(u).astype(int); fr=u-b
    tot=np.zeros((w.sum(),3))
    for o in [(i,j,kk) for i in (0,1) for j in (0,1) for kk in (0,1)]:
        idx=np.clip(b+np.array(o),0,N-1); wt=np.prod(np.where(np.array(o)==1,fr,1-fr),axis=1)
        tot+=wt[:,None]*acc[idx[:,0],idx[:,1],idx[:,2]]
    ga[w]=tot
c=H.finest.center; r=np.linalg.norm(x-c,axis=1); rh=(x-c)/np.maximum(r,1e-9)[:,None]
gr=(ga*rh).sum(1); ar=(ak*rh).sum(1)
for lo_,hi_ in ((0,0.3),(0.3,0.6),(0.6,1),(1,2),(2,4),(4,8)):
    w=kp&(r>=lo_)&(r<hi_)
    if w.sum()>5: print(f"r {lo_}-{hi_} AU: n_kp={w.sum()} <g_r>={gr[w].mean():+.3e} <a_p,r>={ar[w].mean():+.3e} ratio={-ar[w].mean()/gr[w].mean():.2f}  zero-a frac={(np.abs(ak[w]).sum(1)==0).mean():.2f} stat lev {np.bincount(ls[w]).nonzero()[0]} leaf {np.unique(ll[w])}")
# shell-based pressure gradient from the particles themselves
v=g.v.to_numpy()[:n].astype(float); wv=g.w.to_numpy()[:n].astype(float); m=g.m.to_numpy()[:n].astype(float)
edges=np.array([0,0.5,1,1.5,2,3,4,5,6,8,10]); P=[];rho=[];rc=[]
for a,b in zip(edges[:-1],edges[1:]):
    s=(r>=a)&(r<b)&(m>0); V=4/3*np.pi*(b**3-a**3)
    if s.sum()<5: P.append(np.nan); rho.append(np.nan); rc.append(0.5*(a+b)); continue
    vb=(m[s,None]*v[s]).sum(0)/m[s].sum()
    # radial-radial momentum flux (bulk deviations about the shell's mean radial flow + random)
    vr=((v[s]-vb)*rh[s]).sum(1); wr=(wv[s]*rh[s]).sum(1)
    vr0=(m[s]*vr).sum()/m[s].sum()
    P.append(((m[s]*((vr-vr0)**2+wr**2)).sum())/V); rho.append(m[s].sum()/V); rc.append(0.5*(a+b))
P=np.array(P);rho=np.array(rho);rc=np.array(rc)
aP=-np.gradient(P,rc)/rho*0.2109**2
for i in range(len(rc)):
    s=(r>=edges[i])&(r<edges[i+1])&kp
    print(f"shell r={rc[i]:4.2f}: -dP/dr/rho={aP[i]:+.3e}  mesh a_p,r (kp mean)={ar[s].mean() if s.any() else np.nan:+.3e}  g_r={gr[s].mean() if s.any() else np.nan:+.3e}")
