import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import json, numpy as np, os
from starsim.run import Simulation
cfg=json.load(open(_o.path.join(_o.environ.get('CKPT_RUN','runs/kpgpu'),'config.json'))); cfg.update(arch=ARCH, profile=False, cfl=0.15, ff_frac=0.01)
st=dict(np.load(_o.environ.get('CKPT_FILE', _o.path.join(_o.environ.get('CKPT_RUN','runs/kpgpu'),'checkpoints','ckpt_00018448.npz'))))
sim=Simulation(cfg,state=st); H=sim.H; g=sim.gas
H.kp_on=True; H.kp_rho_on=1e-13; H.kp_rho_off=1e-13/3
g.kp_msplit[None]=0.0625*float(sim.m0); H.kp_scheme=2; H.kp_ngb=64
H.deposit(); H.gravity()
R,off=H.random_lattice()
for l in H.levels: l.particle_locals(R,off,H.M)
H.kp_setup(); H.kp_forces()
H.kp_scheme=0; d0=H.level_timesteps(0.15,0.01); H.kp_scheme=2; d1=H.level_timesteps(0.15,0.01)
print("level dt mesh-only:", np.round(d0,4)); print("level dt with SPH :", np.round(d1,5))
S=H.sph; n=g.n[None]; kp=g.kp.to_numpy()[:n]>0.5
h=S.h.to_numpy()[:n][kp]; vs=S.vsig.to_numpy()[:n][kp]; cs=S.cs.to_numpy()[:n][kp]; lev=g.lev_leaf.to_numpy()[:n][kp]
dx=np.array([l.dx for l in H.levels])
print("stats",S.stats()); r=h/dx[lev]
print("h/dx_leaf percentiles", np.percentile(r,[0,1,50,99,100]).round(3))
print("vsig/cs percentiles", np.percentile(vs/np.maximum(cs,1e-9),[0,50,99,99.9,100]).round(2), "cs median",np.median(cs))
i=np.argmin(h/vs); print("worst: h",h[i],"vsig",vs[i],"cs",cs[i],"lev",lev[i])
for it in range(3):
    H.kp_forces(); print("pass",it,"level dt SPH:", np.round(H.level_timesteps(0.15,0.01),6))
    h=S.h.to_numpy()[:n][kp]; vs=S.vsig.to_numpy()[:n][kp]; i=np.argmin(h/vs); print("  worst h",h[i],"vsig",vs[i],"cs",S.cs.to_numpy()[:n][kp][i],"cnt",S.cnt.to_numpy()[:n][kp][i], "lev",lev[i], "h/vsig pct", np.percentile(h/vs,[0,0.1,1,50]))
