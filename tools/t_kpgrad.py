import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import numpy as np, taichi as ti, sys
ti.init(arch=getattr(ti, ARCH), random_seed=1)
from starsim.dsmc import Gas
from starsim.hierarchy import Hierarchy
from starsim.constants import yr
n=int(sys.argv[1]); NG=32; T0=50.0; A=float(sys.argv[2]) if len(sys.argv)>2 else 0.3
g=Gas(n+10); H=Hierarchy(g,N=NG,L=32.0,max_levels=1,radiation=False,gravity=False)
lo=np.array(H.root.lo_f[None]); c=lo+16
rng=np.random.default_rng(0)
# density rho ∝ 1 + A sin(2 pi x / 16 AU) along x, uniform T, in a 24 AU cube
pts=[]
while sum(len(p) for p in pts)<n:
    x=c+(rng.random((n,3))-0.5)*24; f=(1+A*np.sin(2*np.pi*(x[:,0]-c[0])/16))/(1+A)
    pts.append(x[rng.random(n)<f])
x=np.concatenate(pts)[:n].astype(np.float32)
g.init_uniform(n,T0,1.0,0.0,e_frac=1.0)
xx=g.x.to_numpy(); xx[:n]=x; g.x.from_numpy(xx); m=g.m.to_numpy(); m[:n]=1e-6; g.m.from_numpy(m)
H.kp_on=True; H.kp_rho_on=0.0; H.kp_rho_off=-1; H.kp_relax=3.0
H.deposit(); H.kp_setup(); H.collide_levels([0.01*yr]); g.kp_lev[None]=1
H.deposit(); H.kp_forces()
imu=g.X*0.5+g.Y/4; c2=g.kmH*T0*imu      # (km/s)^2: isothermal sound speed squared
X=(g.x.to_numpy()[:n,0]-c[0]); ak=g.akp.to_numpy()[:n,0]
k=2*np.pi/16; expect=-c2*A*k*np.cos(k*X)/(1+A*np.sin(k*X))
sel=np.abs(X)<10
for lo_,hi_ in ((-10,-6),(-6,-2),(-2,2),(2,6),(6,10)):
    s=(X>=lo_)&(X<hi_)
    print(f"x {lo_:+d}..{hi_:+d}: mesh a_x={ak[s].mean():+.3e}  expected={expect[s].mean():+.3e}  ratio={ak[s].mean()/expect[s].mean():.2f}")
print("rms noise relative to expected amplitude:", np.std(ak[sel]-expect[sel])/np.abs(expect[sel]).max())
