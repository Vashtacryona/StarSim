# numerical heat conduction of the collision step: hot sphere (2T, half density, equal
# pressure) in uniform gas, no gravity; one mesh level with 1 AU cells; time step a small
# fraction of the cell crossing time, as in a collapsing core.  modes: base | cap | free
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import sys, numpy as np, taichi as ti
ti.init(arch=getattr(ti, ARCH), random_seed=1)
from starsim.dsmc import Gas
from starsim.hierarchy import Hierarchy
from starsim.constants import yr
mode=sys.argv[1]; dt_yr=float(sys.argv[2]); n=int(sys.argv[3]) if len(sys.argv)>3 else 150000
NG=int(sys.argv[4]) if len(sys.argv)>4 else 32
T0=50.0; Rh=4.0
g=Gas(n+10); 
H=Hierarchy(g, N=NG, L=32.0, max_levels=1, radiation=False, gravity=False)
lo=H.root.lo_f[None].to_numpy() if hasattr(H.root.lo_f[None],'to_numpy') else np.array(H.root.lo_f[None])
c=lo+16.0
rng=np.random.default_rng(0)
# uniform outside, half density inside the hot sphere
pts=[]
while sum(len(p) for p in pts)<n:
    x=c+(rng.random((n,3))-0.5)*24.0
    r=np.linalg.norm(x-c,axis=1)
    keep=(r>Rh)|(rng.random(n)<0.5)
    pts.append(x[keep])
x=np.concatenate(pts)[:n].astype(np.float32)
r=np.linalg.norm(x-c,axis=1); hot=r<Rh
g.init_uniform(n,T0,1.0,0.0,e_frac=1.0)
v=g.v.to_numpy(); v[:n][hot]*=np.sqrt(2.0); g.v.from_numpy(v)
e=g.e.to_numpy(); e[:n][hot]*=2.0; g.e.from_numpy(e)   # internal energy roughly with T (cold H2: small)
xx=g.x.to_numpy(); xx[:n]=x; g.x.from_numpy(xx)
m=g.m.to_numpy(); m[:n]=1e-6; g.m.from_numpy(m)
if 'cap' in mode: g.coll_f[None]=float(__import__('os').environ.get('CAPF','1.0'))
if 'nn' in mode: g.nn_pair=True
@ti.kernel
def drift(dt: ti.f32):
    for p in range(g.n[None]):
        g.x[p]+=g.v[p]*dt
kms_to_auyr=1e5*yr/1.496e13
def Tin(R):
    xx=g.x.to_numpy()[:n]; vv=g.v.to_numpy()[:n]; rr=np.linalg.norm(xx-c,axis=1); w=rr<R
    vb=vv[w].mean(0); s2=((vv[w]-vb)**2).mean()*1e10
    return 2.38*1.6726e-24*s2/1.380649e-16, w.sum()
t=0.0; out=[]
for step in range(100000):
    if step%max(1,int(round(2.0/dt_yr)))==0:
        T1,n1=Tin(2.0); T2,n2=Tin(Rh)
        print(f"{mode} N={NG} n={n} dt={dt_yr} t={t:6.1f} T(r<2)={T1:6.1f} T(r<4)={T2:6.1f} n={n1},{n2}",flush=True)
    if t>=24: break
    drift(dt_yr*kms_to_auyr); t+=dt_yr
    H.deposit()
    if mode!='free':
        H.collide_levels([dt_yr*yr])
