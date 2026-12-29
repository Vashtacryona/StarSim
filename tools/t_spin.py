# Where a rotating run's spin goes, from its snapshots (14 Dec; CPU, reads only):  python tools/t_spin.py MODE RUN_NAME [...]   (names in runs/)
#   ledger: total Lz against the first snapshot, what the escaped gas carried (estimated from the outflow near the box faces), the rest
#   shells: <j_z> +- sampling error of the mass shells 0-1-2-10-25-50-75% over time (without friction each keeps its own)
#   core:   the gas above 1e-12 g/cm^3 over time: <j_z>, v_phi / circular, flattening
import sys,glob,json,numpy as np
from scipy.spatial import cKDTree
GM1=887.1
def rd(f):
    b=open(f,'rb').read(); i=b.index(b'{'); n=int(np.frombuffer(b[i-4:i],'u4')[0]); h=json.loads(b[i:i+n]); o=i+n
    g={a['name']:a for a in h['arrays']}
    return h,[np.frombuffer(b,g[k]['dtype'],int(np.prod(g[k]['shape'])),o+g[k]['offset']).reshape(g[k]['shape']).astype(float) for k in('x','v','m','rho','T')]
def ledger(fs):
    prev=None; esc=0.; n=0
    for f in fs:
        h,(x,v,m,rho,T)=rd(f); jz=x[:,0]*v[:,1]-x[:,1]*v[:,0]; L=(m*jz).sum(); M=m.sum()
        e=np.abs(x)/(0.5*h['box_AU']); ax=e.argmax(1)
        w=np.take_along_axis(v*np.sign(x),ax[:,None],1)[:,0].clip(0)*(e.max(1)>0.93)*m; je=(w*jz).sum()/max(w.sum(),1e-30)
        if prev is None: L0,M0=L,M
        else: esc+=(prev[0]-M)*0.5*(prev[1]+je)
        prev=(M,je)
        if n%max(len(fs)//8,1)==0 or f==fs[-1]: print('  t %7.0f  mass %+.4f  Lz %+.4f  carried off %+.4f  rest %+.4f'%(h['t_yr'],M/M0-1,L/L0-1,-esc/L0,(L+esc)/L0-1))
        n+=1
sh=[(0,.01),(.01,.02),(.02,.1),(.1,.25),(.25,.5),(.5,.75)]
mode=sys.argv[1]
for r in sys.argv[2:]:
    fs=sorted(glob.glob(f'runs/{r}/snapshots/*.ssnp')); print(r); last=-1e9
    if mode=='ledger': ledger(fs); continue
    for f in fs:
        h,(x,v,m,rho,T)=rd(f); t=h['t_yr']; rc=np.sort(rho)[-200:].mean()
        if mode=='shells':
            if t-last<12000 and f!=fs[-1]: continue
        elif rc<3e-11 : continue
        last=t
        dd=cKDTree(x).query(x,33)[0][:,-1]; top=np.argsort(dd)[:200]
        c=np.average(x[top],axis=0,weights=m[top])
        if mode=='shells' and rc<1e-17: c=np.average(x,axis=0,weights=m)
        rr=np.linalg.norm(x-c,axis=1);p=np.argsort(rr);cm=np.cumsum(m[p]);
        k=p[:max(500,0)]; vc=np.average(v[k],axis=0,weights=m[k]); y=x-c;u=v-vc;j=y[:,0]*u[:,1]-y[:,1]*u[:,0]
        if mode=='shells':
            s=''
            for lo,hi in sh:
                B=p[(cm>=lo)&(cm<hi)]; s+=' %7.2f±%.1f'%(np.average(j[B],weights=m[B]),j[B].std()/len(B)**.5)
            print('  t %7.0f rho_c %.1e'%(t,rc),s, ' r(2%%) %.0f AU'%rr[p[np.searchsorted(cm,.02)]])
        else:
            d=(rho>1e-12)&(rr<300); I=(m[d][:,None,None]*y[d][:,:,None]*y[d][:,None,:]).sum(0)/m[d].sum();ev=np.sqrt(np.linalg.eigvalsh(I))
            Mi=np.empty(len(m));Mi[p]=cm;R=np.hypot(y[:,0],y[:,1])+1e-9;vk=np.sqrt(GM1*Mi/rr.clip(1e-6))
            print('  t %7.0f rho_c %.2e T_c %4.0f M %.4f <j> %.3f±%.3f vphi/vk %.3f c/a %.2f b/a %.2f'%(t,rc,np.median(T[np.argsort(-rho)[:200]]),m[d].sum(),np.average(j[d],weights=m[d]),j[d].std()/d.sum()**.5,np.average((j/R/vk)[d],weights=m[d]),ev[0]/ev[2],ev[1]/ev[2]))
