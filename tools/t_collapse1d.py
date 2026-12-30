# Does a run's cloud collapse at the right time?  (30 Dec; CPU, reads only)   python tools/t_collapse1d.py RUN_NAME [...]
#   An independent 1-D spherical Lagrangian calculation of the same starting cloud (preset bonnor_ebert, vacuum outside, no rotation),
#   given the run's own temperature by mass shell and time (from its snapshots), against the run: times [yr] at which rho_c
#   passes 1e-17, 1e-16 and 1e-14 g/cm^3.  The timing is very sensitive to temperature: 9 / 10 / 11 / 12 K everywhere gives
#   89,900 / 103,100 / 122,300 / 169,900 yr to 1e-14 (overdensity 1.355), so a few % in time is agreement.
import sys,glob,os,json,re; RUNS=sys.argv[1:]; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT); os.chdir(ROOT)
exec(open('tools/t_spin.py').read().split('mode=sys.argv[1]')[0])          # rd(): snapshot reader
from starsim.presets import _lane_emden_isothermal, cs_kms, G, M_sun, AU
yr=3.15576e7; fr=np.array([.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.97])
def temps(r):
    ts=[];TT=[];VV=[]
    for f in sorted(glob.glob(f'runs/{r}/snapshots/*.ssnp')):
        h,(x,v,m,rho,T)=rd(f); 
        if ts and h['t_yr']-ts[-1]<2500: continue
        rc=np.sort(rho)[-200:].mean()
        if rc>1e-14: break
        c=np.average(x[np.argsort(-rho)[:200]],axis=0) if rc>1e-17 else np.average(x,axis=0,weights=m)
        q=np.linalg.norm(x-c,axis=1);p=np.argsort(q);cm=np.cumsum(m[p])/m.sum(); e=np.concatenate([[0],.5*(fr[1:]+fr[:-1]),[1]])
        TT.append([np.average(T[p][(cm>=a)&(cm<b)],weights=m[p][(cm>=a)&(cm<b)]) for a,b in zip(e,e[1:])]); ts.append(h['t_yr'])
    return np.array(ts),np.array(TT)
def run(tT,n=400,od=1.355,T=10.,mass=1.):
    xi,psi,dpsi=_lane_emden_isothermal(6.9); cs0=cs_kms(T)*1e5; md=xi[-1]**2*dpsi[-1]
    rc=(cs0**3*md/(mass*M_sun))**2/(4*np.pi*G**3)*od**2; a=cs0/np.sqrt(4*np.pi*G*rc)
    m=xi**2*dpsi/md*mass*M_sun; r=xi*a; q=np.linspace(0,1,n+1); mf=mass*M_sun*(0.3*q**3+0.7*q**2); R=np.interp(mf,m,r); R[0]=0
    dm=np.diff(mf); mm=.5*(mf[1:]+mf[:-1])/mf[-1]; v=np.zeros(n+1); mh=np.empty(n+1); mh[1:-1]=.5*(dm[1:]+dm[:-1]); mh[-1]=.5*dm[-1]; mh[0]=1
    t=0; out={}; marks=[1e-17,1e-16,1e-14]; k=0; nt=0; ts,TT=tT
    while k<3 and t<4e5*yr:
        if nt%20==0:
            Tg=np.interp(mm,fr,[np.interp(t/yr,ts,TT[:,j]) for j in range(len(fr))]); c2=cs0**2*Tg/T
        dr=np.diff(R); dv=np.diff(v); rho=dm/(4/3*np.pi*np.diff(R**3)); cs=np.sqrt(c2)
        p=rho*c2+np.where(dv<0,rho*(2*dv**2-.5*cs*dv),0.); pp=np.append(p,0.)
        g=np.zeros(n+1); g[1:]=-4*np.pi*R[1:]**2*(pp[1:]-pp[:-1])/mh[1:]-G*mf[1:]/R[1:]**2
        dt=.2*np.min(dr/(cs+4*np.abs(dv))); v+=g*dt; v[0]=0; R=R+v*dt; t+=dt; nt+=1
        while k<3 and rho[0]>marks[k]: out[marks[k]]=round(t/yr); k+=1
    return out
for r in RUNS:
    a=json.load(open(f'runs/{r}/config.json'))['preset_args']
    tT=temps(r); o=run(tT,od=a.get('overdensity',1.1),T=a.get('T',10.),mass=a.get('mass',1.))
    sim={}
    for l in open(f'runs/{r}/console.txt',errors='ignore'):
        g=re.match(r't=([\d.]+) yr.*rho_c=([\d.e+-]+)',l)
        if g:
            for k in (1e-17,1e-16,1e-14):
                if float(g[2])>k and k not in sim: sim[k]=round(float(g[1]))
    print(r,'\n  sim     ',sim,'\n  1-D, own T',o); 
    for i in range(0,len(tT[0]),max(len(tT[0])//5,1)): print('   T(mass) t=%6.0f'%tT[0][i],' '.join('%.1f'%z for z in tT[1][i]))
