"""Mixture local search with PAIR-combo novelty constraint (calibrated: blocked <=55.5, passed >=57.4)."""
import sys, pickle, itertools, glob, numpy as np; sys.path.insert(0,'research/c5')
from mixopt import Mix
import crowd5
TEXTBOOK=['B','upbeta','negfund','M','K','mom3','lo336','maxret','skew36','betaasym','vol168','corrmkt168','hi1000','momv30','f5slow']
def build_pool():
    P=dict(crowd5.load())
    for c in TEXTBOOK:
        f=f'cache/gf_cmp_{c}.npy'
        if glob.os.path.exists(f): P['cmp_'+c]=np.load(f)
    for f in glob.glob('cache/gf_absf5_*.npy'): P[f[9:-4]]=np.load(f)
    for k in ['occT2','occX2','occv2']: P[k]=np.load(f'cache/gf_{k}.npy')
    for k in ['v2','v3','v5','v7','v8','v9','v11','v12','v15','dv3b','demo','demoeng']: P['up_'+k]=np.load(f'cache/gf_{k}.npy')
    for f in glob.glob('cache/gf_cons_*.npy'): P[f[9:-4]]=np.load(f)
    names=list(P); A=np.stack([P[k] for k in names]).astype(np.float32); T=A.shape[1]
    G=np.einsum('ktd,ltd->kl',A.astype(np.float64),A.astype(np.float64))/T
    return names,A,G
_FULL=None
def full_single(s):
    global _FULL
    if _FULL is None:
        nm,A,G=build_pool(); P={n:A[i] for i,n in enumerate(nm)}
        for f in glob.glob('cache/gf_cmp_*.npy'): P[f[9:-4]]=np.load(f)
        _FULL=(list(P),np.stack([P[k] for k in P]).astype(np.float32))
    n,A=_FULL; m=np.abs(np.einsum('ktd,td->k',A,s)/A.shape[1])
    nov=np.array([x.startswith('cmp_') and x[4:] not in TEXTBOOK for x in n])
    i=int(np.where(~nov,m,-1).argmax()); j=int(np.where(nov,m,-1).argmax())
    return float(np.degrees(np.arccos(min(1,m[i])))),n[i],float(np.degrees(np.arccos(min(1,m[j])))),n[j]
def pair_angle(s,names,A,G,top=30):
    T=A.shape[1]; m=np.einsum('ktd,td->k',A,s)/T
    single=np.degrees(np.arccos(min(1,np.abs(m).max()))); ks=names[int(np.abs(m).argmax())]
    order=np.argsort(-np.abs(m))[:top]; best=0; bp=None
    for i,j in itertools.combinations(order,2):
        Gi=G[np.ix_([i,j],[i,j])]+1e-9*np.eye(2); mi=m[[i,j]]; v=float(np.sqrt(max(0,mi@np.linalg.solve(Gi,mi))))
        if v>best: best,bp=v,(names[i],names[j])
    return float(single),ks,float(np.degrees(np.arccos(min(1,best)))),bp
if __name__=='__main__':
    tag,thr_pair,thr_single,iters,seed=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
    THR_NOVEL=57.0
    M=Mix(tag); C=M.comps; K=len(C); names,A,G=build_pool(); rng=np.random.default_rng(seed)
    def obj(w):
        e=M.edge(w); s=M.traj(w); _,_,a2,p2=pair_angle(s,names,A,G); a1,k1,an,kn=full_single(s)
        pen=max(0,thr_pair-a2)*0.003+max(0,thr_single-a1)*0.003+max(0,THR_NOVEL-an)*0.003
        return e.mean()+0.5*e.min()-pen,e,a1,k1+'|nov:%s %.1f'%(kn,an),a2,p2
    starts=[np.ones(K)/K]+[rng.dirichlet(np.ones(K)*0.7) for _ in range(5)]
    if len(sys.argv)>6:
        w0=pickle.load(open(sys.argv[6],'rb')); starts.append(np.array([w0.get(c,0) for c in C]))
    best=max(((obj(w),w) for w in starts),key=lambda x:x[0][0]); f,w=best; fb=f[0]
    print('start',round(fb,4),round(f[1].mean(),4),round(f[2],1),round(f[4],1),f[5],flush=True)
    for it in range(iters):
        j=rng.integers(K); w2=w.copy(); mv=rng.choice(['up','down','zero','swap'])
        if mv=='up': w2[j]=w2[j]*1.5+0.02
        elif mv=='down': w2[j]*=0.6
        elif mv=='zero': w2[j]=0
        else: i=rng.integers(K); w2[i],w2[j]=w2[j],w2[i]
        if w2.sum()<=0: continue
        w2=w2/w2.sum(); f2=obj(w2)
        if f2[0]>fb: w,fb,f=w2,f2[0],f2; print(it,'obj %.4f mean %.4f min %.4f single %.1f %s pair %.1f %s'%(fb,f[1].mean(),f[1].min(),f[2],f[3],f[4],f[5]),flush=True)
    print('FINAL mean %.4f min %.4f files %s single %.1f %s pair %.1f %s'%(f[1].mean(),f[1].min(),np.round(f[1],4),f[2],f[3],f[4],f[5]))
    print({c:round(x,3) for c,x in zip(C,w) if x>0.005})
    pickle.dump(dict(zip(C,w)),open(f'runs/mixls2_{tag}_{int(thr_pair)}_{seed}.pkl','wb'))
