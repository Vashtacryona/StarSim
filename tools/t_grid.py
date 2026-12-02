# Grid-artefact checks of the kinetic-pressure mode (no gravity), through the real kernels.
#   python t_grid.py {blast|static} [n] [N] [levels]      env KPSCHEME=0/1/...
#   blast : over-pressured sphere (T x10, radius R0 AU) in uniform gas -> is the expansion isotropic?
#   static: uniform gas at rest -> does a grid pattern or energy drift appear?
import os as _o, sys as _s
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))   # project root
ARCH = _o.environ.get('STARSIM_ARCH', 'cpu')   # set STARSIM_ARCH=cuda to run on the GPU
import sys, os, numpy as np, taichi as ti
ti.init(arch=getattr(ti, ARCH), random_seed=1)
from starsim.dsmc import Gas
from starsim.hierarchy import Hierarchy
from starsim.constants import yr
test=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 120000
NG=int(sys.argv[3]) if len(sys.argv)>3 else 32; NL=int(sys.argv[4]) if len(sys.argv)>4 else 1
R0=float(os.environ.get('R0','2.0')); T0=50.0; TH=float(os.environ.get('TH','10'))
g=Gas(int(n*(1+1.2*float(os.environ.get('CON','10'))))+10)
H=Hierarchy(g, N=NG, L=32.0, max_levels=max(NL,1), radiation=False, gravity=False)
for k in range(1,NL):
    H.add_level(o=np.array([NG//4, NG//4, NG//4]) if os.environ.get('BOXC') else np.array([NG//4+1, NG//4, NG//4-1]))
H.kp_scheme=int(os.environ.get('KPSCHEME','0')); H.kp_nmin=float(os.environ.get('KPNMIN','8'))
H.sph_nlist=os.environ.get('SPH_NLIST','0')=='1'     # with KPSCHEME=2: --sph-nlist on
lo=np.array(H.root.lo_f[None]); c=lo+16.0
rng=np.random.default_rng(0)
x=(c+(rng.random((n,3))-0.5)*24.0)
if os.environ.get('SPH','1')=='1': x=x[np.linalg.norm(x-c,axis=1)<12.0]; n=len(x)   # spherical cloud: no cube faces/corners
if test=="contact":   # dense cold sphere in pressure balance with hot thin gas (density x CON, T / CON)
    CON=float(os.environ.get('CON','10'))
    r=np.linalg.norm(x-c,axis=1); x=x[r>R0]
    nin=int(len(x)*CON*(4/3*np.pi*R0**3)/(4/3*np.pi*(12.0**3-R0**3)))
    u=rng.normal(size=(nin,3)); u/=np.linalg.norm(u,axis=1)[:,None]; u*=R0*rng.random(nin)[:,None]**(1/3)
    x=np.concatenate([x,c+u]); n=len(x)
x=x.astype(np.float32)
r=np.linalg.norm(x-c,axis=1)
Tp=np.full(n,T0)
if test=="blast": Tp[r<R0]=TH*T0
if test=="contact": Tp[r<R0]=T0/CON
g.init_uniform(n,T0,1.0,0.0,e_frac=1.0)
v=g.v.to_numpy(); v[:n]*=np.sqrt(Tp/T0)[:,None]; g.v.from_numpy(v)
xx=g.x.to_numpy(); xx[:n]=x; g.x.from_numpy(xx)
m=g.m.to_numpy(); m[:n]=1e-6; g.m.from_numpy(m)
imu=g.X*0.5+g.Y/4; vu=np.sqrt(g.kmH*T0*imu)
dxf=32.0/NG/2**(NL-1); cs=np.sqrt(5/3)*vu*np.sqrt(TH)*0.2109
dt=float(os.environ.get("DTF","0.2"))*dxf/cs
H.kp_on=True; H.kp_rho_on=0.0; H.kp_rho_off=-1.0; H.kp_relax=3.0
@ti.kernel
def drift(d: ti.f32):
    for p in range(g.n[None]):
        g.x[p]+=g.v[p]*d
def energy():
    nn=g.n[None]; mm=g.m.to_numpy()[:nn].astype(float)
    vv=g.v.to_numpy()[:nn].astype(float); ww=g.w.to_numpy()[:nn].astype(float); ee=g.e.to_numpy()[:nn].astype(float)
    return (mm*(0.5*((vv**2).sum(1)+(ww**2).sum(1))+ee)).sum()
def aniso():
    nn=g.n[None]; xx=g.x.to_numpy()[:nn].astype(float); vv=g.v.to_numpy()[:nn].astype(float); mm=g.m.to_numpy()[:nn]
    d=xx-c; R=np.linalg.norm(d,axis=1)+1e-9; nh=d/R[:,None]; amax=np.abs(nh).max(1); vr=(vv*nh).sum(1)
    out=[]
    for r0,r1 in [(0.5*R0,2*R0),(2*R0,4*R0),(4*R0,8*R0)]:
        s=(R>r0)&(R<r1); ax=s&(amax>0.966); dg=s&(amax<0.65)
        iso=0.102
        fa=mm[ax].sum()/max(mm[s].sum(),1e-30)/iso
        out.append(f"r{r0:.0f}-{r1:.0f}: axis-cone mass x{fa:.2f} vr ax/diag {np.average(vr[ax],weights=mm[ax]) if ax.any() else 0:+.3f}/{np.average(vr[dg],weights=mm[dg]) if dg.any() else 0:+.3f}")
    return "  ".join(out)
def imprint():
    # position-within-cell structure on the finest level and checkerboard parity of cell counts
    l=H.levels[-1]; nn=g.n[None]; xx=g.x.to_numpy()[:nn].astype(float)
    lo_l=np.array(l.lo_f[None]); dx=l.dx; u=(xx-lo_l)/dx
    ins=np.all((u>2)&(u<NG-2),axis=1)&(np.linalg.norm(xx-c,axis=1)<9.0); u=u[ins]
    fr=u-np.floor(u); A=np.abs(np.exp(2j*np.pi*fr).mean(0)).max()*np.sqrt(len(fr))   # ~1 for random
    idx=np.floor(u).astype(int); cnt=np.zeros((NG,)*3); np.add.at(cnt,tuple(idx.T),1)
    ctr=lo_l+(np.indices((NG,)*3).reshape(3,-1).T+0.5)*dx; sel=(np.linalg.norm(ctr-c,axis=1)<8.0).reshape((NG,)*3)
    sub=cnt[sel]; par=((-1.0)**np.indices((NG,)*3).sum(0))[sel]
    cb=(sub*par).mean()/np.sqrt(sub.mean()/sub.size)   # in sigma (Poisson)
    var=sub.var()/sub.mean()    # 1 for Poisson
    return f"in-cell phase amp {A:.1f}sig  checkerboard {cb:+.1f}  count var/Poisson {var:.2f}"
def contact():
    nn=g.n[None]; xx=g.x.to_numpy()[:nn].astype(float); vv=g.v.to_numpy()[:nn].astype(float); mm=g.m.to_numpy()[:nn]
    d=xx-c; R=np.linalg.norm(d,axis=1)+1e-9; nh=d/R[:,None]; amax=np.abs(nh).max(1); vr=(vv*nh).sum(1)
    s=(R>R0-1.5)&(R<R0+1.5); ax=s&(amax>0.966); dg=s&(amax<0.65)
    rms=lambda w: np.sqrt(np.average((vv[w]**2).sum(1),weights=mm[w]))
    s2=(R>R0+1.5)&(R<R0+4); ax2=s2&(amax>0.966); dg2=s2&(amax<0.65)
    return (f"surface: bulk rms axis {rms(ax):.3f} diag {rms(dg):.3f} vr axis {np.average(vr[ax],weights=mm[ax]):+.3f} diag {np.average(vr[dg],weights=mm[dg]):+.3f} | outside: rms axis {rms(ax2):.3f} diag {rms(dg2):.3f} "
            f"vr axis {np.average(vr[ax2],weights=mm[ax2]):+.3f} diag {np.average(vr[dg2],weights=mm[dg2]):+.3f} mass axis/iso {mm[ax2].sum()/mm[s2].sum()/0.102:.2f}  (vu={vu:.3f})")
E0=energy(); t=0.0
tend=float(os.environ.get('TEND', {"blast":4*R0/cs*1.0, "static":200*dt, "contact":3*R0/cs}[test]))
def kick_all():
    for l in H.levels: l.kick_rung(0, dt)
H.deposit(); H.kp_setup(); H.kp_forces(); H.collide_levels([dt*yr]*NL); H.deposit(); H.kp_forces()
nsteps=int(round(tend/dt)); nextp=0
print(f"{test} levels={NL} N={NG} n={n} dt={dt:.4f} steps={nsteps} scheme={os.environ.get('KPSCHEME','0')}  init: {imprint()}",flush=True)
Rtot=0.0
for i in range(1,nsteps+1):
    kick_all(); drift(dt*0.2109); t+=dt
    H.deposit(); H.kp_forces()
    if os.environ.get('POWER') and i<=6:
        nn=g.n[None]; mm=g.m.to_numpy()[:nn].astype(float); vv=g.v.to_numpy()[:nn].astype(float); aa=g.akp.to_numpy()[:nn].astype(float); ee=g.ekp.to_numpy()[:nn].astype(float)
        kpm=g.kp.to_numpy()[:nn]>0.5
        P1=(mm*(vv*aa).sum(1))[kpm].sum(); P2=(mm*ee)[kpm].sum(); ref=(mm*np.abs(ee))[kpm].sum()
        Pm=(mm[:,None]*aa)[kpm].sum(0)
        print(f"   power: sum m v.a={P1:+.3e} sum m du/dt={P2:+.3e} total={P1+P2:+.3e} (scale {ref:.2e}) momentum rate {Pm} ", H.sph.stats() if hasattr(H,'sph') and H.sph else '', flush=True)
    kick_all()
    H.collide_levels([dt*yr]*NL)
    R=float(g.kp_R[None]); g.kp_R[None]=0.0; Ew,nk=g.kp_energy()
    if Ew>0: g.kp_scale(float(np.sqrt(max(1+R/Ew,0.25)))); Rtot+=R
    if i>=nextp or i==nsteps:
        nextp+=max(nsteps//int(os.environ.get('NPRINT','5')),1)
        msg=aniso() if test=="blast" else (contact() if test=="contact" else imprint())
        _x=g.x.to_numpy()[:g.n[None]]; _w=g.w.to_numpy()[:g.n[None]]
        msg+=f"  outside r>14: {(np.linalg.norm(_x-c,axis=1)>14).sum()}  max|w| {np.abs(_w).max():.2f}"
        if hasattr(H,'sph') and H.sph is not None: msg+=f" {H.sph.stats()} cnt<10: {(H.sph.cnt.to_numpy()[:g.n[None]]<10).sum()}" 
        print(f"  step {i:4d} kp={g.kp.to_numpy()[:g.n[None]].mean():.2f} t={t:.3f}  dE/E={(energy()-E0)/abs(E0):+.2e} (booked fix {Rtot/abs(E0)*1e-0:+.1e})  {msg}",flush=True)
