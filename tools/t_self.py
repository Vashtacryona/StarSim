# self-force of a single kinetic-pressure particle in an empty mesh, vs its position within a cell
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import numpy as np, taichi as ti, os
ti.init(arch=getattr(ti, ARCH))
from starsim.dsmc import Gas
from starsim.hierarchy import Hierarchy
g=Gas(16); H=Hierarchy(g,N=16,L=16.0,max_levels=1,radiation=False,gravity=False)
H.kp_scheme=int(os.environ.get('KPSCHEME','0')); H.kp_nmin=float(os.environ.get('KPNMIN','8'))
lo=np.array(H.root.lo_f[None])
g.init_uniform(1,50.0,1.0,0.0)
g.n[None]=1
for f in [0.0,0.1,0.25,0.4,0.5,0.6,0.75,0.9]:
    x=g.x.to_numpy(); x[0]=lo+np.array([8+f,8.7,8.7]); g.x.from_numpy(x)
    v=g.v.to_numpy(); v[0]=0; g.v.from_numpy(v)
    w=g.w.to_numpy(); w[0]=[0.3,0.3,0.3]; g.w.from_numpy(w)
    k=g.kp.to_numpy(); k[0]=1; g.kp.from_numpy(k)
    m=g.m.to_numpy(); m[0]=1e-6; g.m.from_numpy(m)
    H.kp_on=True; H.deposit(); H.kp_setup()
    gl=g.lev_stat.to_numpy(); 
    H.kp_forces()
    print(f"position in cell (0=face) {f:.2f}: a = {g.akp.to_numpy()[0]}  [(km/s)^2/AU]   w^2/(2dx)={0.09/2:.3f}")
l=H.root; print("akc max", np.abs(l.akc.to_numpy()).max(), "kok sum", l.kok.to_numpy().sum(), "pcn sum", l.pcn.to_numpy().sum(), "lev_leaf", g.lev_leaf.to_numpy()[0], "kp", g.kp.to_numpy()[0])
