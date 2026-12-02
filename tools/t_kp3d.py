# 3-D checks of the kinetic-pressure mode through the real kernels, no gravity, one level.
#   python t_kp3d.py {hot|sod|static} {kp|base} [n] [N] [dt_frac]
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import sys, numpy as np, taichi as ti
ti.init(arch=getattr(ti, ARCH), random_seed=1)
from starsim.dsmc import Gas
from starsim.hierarchy import Hierarchy
from starsim.constants import yr
test=sys.argv[1]; mode=sys.argv[2]
n=int(sys.argv[3]) if len(sys.argv)>3 else 120000
NG=int(sys.argv[4]) if len(sys.argv)>4 else 32
T0=50.0
g=Gas(n+10)
H=Hierarchy(g, N=NG, L=32.0, max_levels=1, radiation=False, gravity=False)
lo=np.array(H.root.lo_f[None]); c=lo+16.0
rng=np.random.default_rng(0)
def fill(region_fn, nn):
    pts=[]; Ts=[]
    while sum(len(p) for p in pts)<nn:
        x=c+(rng.random((nn,3))-0.5)*24.0
        keep,T=region_fn(x)
        pts.append(x[keep]); Ts.append(T[keep])
    return np.concatenate(pts)[:nn].astype(np.float32), np.concatenate(Ts)[:nn]
if test=="hot":
    def reg(x):
        r=np.linalg.norm(x-c,axis=1); hot=r<4.0
        return (~hot)|(rng.random(len(x))<0.5), np.where(hot,2*T0,T0)
elif test=="sod":
    def reg(x):
        left=x[:,0]<c[0]
        return left|(rng.random(len(x))<0.125), np.where(left,T0,0.8*T0)
else:
    def reg(x): return np.ones(len(x),bool), np.full(len(x),T0)
x,Tp=fill(reg,n)
g.init_uniform(n,T0,1.0,0.0,e_frac=1.0)
v=g.v.to_numpy(); v[:n]*=np.sqrt(Tp/T0)[:,None]; g.v.from_numpy(v)
xx=g.x.to_numpy(); xx[:n]=x; g.x.from_numpy(xx)
m=g.m.to_numpy(); m[:n]=1e-6; g.m.from_numpy(m)
imu=g.X*0.5+g.Y/4; vu=np.sqrt(g.kmH*T0*imu)       # km/s: isothermal sound speed of the left/ambient gas
dx=32.0/NG; cs=np.sqrt(5/3)*vu*np.sqrt(2.0)*0.2109  # AU/yr, hottest gas
dt=float(sys.argv[5]) if len(sys.argv)>5 else 0.3*dx/cs
if test=="hot": dt/=10                               # tiny steps, as deep in a core
if mode=="kp":
    H.kp_on=True; H.kp_rho_on=0.0; H.kp_rho_off=-1.0; H.kp_relax=float(__import__('os').environ.get('KPRELAX','3'))
@ti.kernel
def drift(d: ti.f32):
    for p in range(g.n[None]):
        g.x[p]+=g.v[p]*d
def energy():
    vv=g.v.to_numpy()[:n].astype(float); ww=g.w.to_numpy()[:n].astype(float); ee=g.e.to_numpy()[:n].astype(float)
    return 0.5*((vv**2).sum()+(ww**2).sum())+ee.sum()
def Tsel(w):
    vv=(g.v.to_numpy()[:n]+g.w.to_numpy()[:n])[w].astype(float); vb=vv.mean(0)
    return ((vv-vb)**2).mean()/(g.kmH*imu)
E0=energy(); t=0.0; x0=g.x.to_numpy()[:n].copy()
tend={"hot":24.0,"sod":30.0,"static":30.0}[test]
H.deposit()
if mode=="kp": H.kp_setup(); H.collide_levels([dt*yr]); H.deposit(); H.kp_forces()
nextp=0.0; Rtot=0.0
while t<tend-1e-9:
    if mode=="kp": H.root.kick_rung(0, dt)
    drift(dt*0.2109); t+=dt
    H.deposit()
    if mode=="kp":
        H.kp_forces(); H.root.kick_rung(0, dt)
    H.collide_levels([dt*yr])
    if mode=="kp":
        R=float(g.kp_R[None]); g.kp_R[None]=0.0; Ew,nk=g.kp_energy()
        if Ew>0: g.kp_scale(float(np.sqrt(max(1+R/Ew,0.25)))); Rtot+=abs(R/Ew)
    if t>=nextp-1e-9:
        nextp+=tend/6
        xx=g.x.to_numpy()[:n]; vv=g.v.to_numpy()[:n]
        if test=="hot":
            r=np.linalg.norm(xx-c,axis=1)
            if t<=dt*1.5: hot0=r<4.0
            ww=g.w.to_numpy()[:n].astype(float); ub=g.ubar.to_numpy()[:n].astype(float); vvv=vv.astype(float)
            ep=((ww**2).sum(1)+((vvv-ub)**2).sum(1))/3/(g.kmH*imu)
            print(f"   tracked hot particles: still inside r<4: {(r[hot0]<4).mean():.2f}  their mean T={ep[hot0].mean():.1f}  cold ones inside: {(r[~hot0]<4).sum()} mean T(cold)={ep[~hot0].mean():.1f}  rms displacement so far={np.sqrt(((xx[hot0]-x0[hot0])**2).sum(1).mean()):.2f} AU")
            print(f"{test} {mode} t={t:5.1f} T(r<4)={Tsel(r<4):6.1f} T(r<2)={Tsel(r<2):6.1f}  dE/E={(energy()-E0)/E0:+.1e}",flush=True)
        elif test=="static":
            r=np.linalg.norm(xx-c,axis=1); w=r<8
            print(f"{test} {mode} t={t:5.1f} T={Tsel(w):6.2f} bulk rms={np.sqrt((vv[w]**2).mean()):.4f} km/s  dE/E={(energy()-E0)/E0:+.1e}",flush=True)
        else:
            print(f"{test} {mode} t={t:5.1f} dE/E={(energy()-E0)/E0:+.1e}",flush=True)
if test=="sod":
    import proto_kp as P
    xx=g.x.to_numpy()[:n]; w=(np.abs(xx[:,1]-c[1])<5)&(np.abs(xx[:,2]-c[2])<5)
    edges=np.linspace(c[0]-12,c[0]+12,49); xc=0.5*(edges[1:]+edges[:-1])
    cnt=np.histogram(xx[w,0],edges)[0]
    rho=cnt/np.median(cnt[:10])
    vv=(g.v.to_numpy()[:n])[w,0]; u=np.histogram(xx[w,0],edges,weights=vv)[0]/np.maximum(cnt,1)
    s=(xc-c[0])/(t*vu*0.2109)                      # similarity variable in units of vu
    ex=P.exact(1.0,0.0,1.0,0.125,0.0,0.1,s,1.0,x0=0.0)
    sel=np.abs(xc-c[0])<9
    print(f"sod {mode}: L1 rho {np.abs(rho-ex[:,0])[sel].mean()/ex[sel,0].mean():.3f}  u {np.abs(u/vu-ex[:,1])[sel].mean()/np.abs(ex[sel,1]).mean():.3f}   dE/E {(energy()-E0)/E0:+.1e}")
    np.save(f"kp3d_sod_{mode}.npy",np.c_[xc,rho,u/vu,ex])
if mode=="kp": print(f"mean |energy correction| per step {Rtot/max(1,round(tend/dt)):.1e} of random-motion energy")
