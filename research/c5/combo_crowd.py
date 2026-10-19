"""Combination crowd: best correlation of a candidate with any 1/2/3-member linear combo of simple signals.
Uses time-mean inner products: corr(s, sum c_k g_k) ~= c.m / sqrt(c' G c)  (rank-signal norms ~ constant)."""
import sys, glob, itertools, numpy as np; sys.path.insert(0,'research/c5')
import crowd5
def pool(include_cmp=True, include_occ=True):
    P=dict(crowd5.load())
    if include_cmp:
        for f in glob.glob('cache/gf_cmp_*.npy'): P[f[9:-4]]=np.load(f)
        for f in glob.glob('cache/gf_absf5_*.npy'): P[f[9:-4]]=np.load(f)
    if include_occ:
        for k in ['occT2','occX2']: P[k]=np.load(f'cache/gf_{k}.npy')
    return P
_G=None
def gram(P):
    global _G
    names=list(P); A=np.stack([P[k] for k in names]).astype(np.float64)    # (K,T,19)
    T=A.shape[1]; G=np.einsum('ktd,ltd->kl',A,A)/T
    _G=(names,A,G); return _G
def best(s, P=None, maxk=3, top=40, exclude=()):
    if _G is None: gram(P or pool())
    names,A,G=_G; T=A.shape[1]
    keep=[i for i,n in enumerate(names) if n not in exclude]
    m=np.einsum('ktd,td->k',A,s)/T
    def mc(idx):
        idx=list(idx); Gi=G[np.ix_(idx,idx)]+1e-9*np.eye(len(idx)); mi=m[idx]
        return float(np.sqrt(max(0,mi@np.linalg.solve(Gi,mi))))
    res={}
    order=sorted(keep,key=lambda i:-abs(m[i]))
    res[1]=max((abs(m[i]),(names[i],)) for i in keep)
    cand=order[:top]
    if maxk>=2: res[2]=max((mc(c),tuple(names[i] for i in c)) for c in itertools.combinations(cand,2))
    if maxk>=3: res[3]=max((mc(c),tuple(names[i] for i in c)) for c in itertools.combinations(cand[:25],3))
    return {k:(round(float(np.degrees(np.arccos(min(1,v[0])))),1),v[1]) for k,v in res.items()}
if __name__=='__main__':
    P=pool(); gram(P)
    SITE={'occv2':56.38,'dv3b':59.19,'v5':62.11,'v3':62.39,'v7':51.35,'v9':50.70,'v11':53.76,'v12':50.03,'v15':48.07,'v2':51.79}
    for k,v in SITE.items():
        s=np.load(f'cache/gf_{k}.npy'); excl=('occT2','occX2') if k in ('occv2',) else ()
        print(f'{k:6s} site {v:6.2f} | combo model:', best(s,exclude=excl), flush=True)
