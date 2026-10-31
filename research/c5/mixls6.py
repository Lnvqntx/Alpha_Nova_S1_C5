"""Mixture search with falsification-aware constraints."""
import sys, pickle, numpy as np; sys.path.insert(0,'research/c5')
from mixopt import Mix
import falsify
tag=sys.argv[1]; thr_pair,thr_single,thr_nov,thr_prox=[float(x) for x in sys.argv[2:6]]; iters=int(sys.argv[6]); seed=int(sys.argv[7])
import mixopt as _mo
class Mix2(Mix):
    def edge(self,w):
        out=[]
        for p in self.files:
            S=sum(wi*self.E[f'{k}@{p}'] for k,wi in zip(self.comps,w) if wi!=0)
            S=_mo.ewmf(S*self._sc(self.E[f'disp{p}'],self.emed[p]),self.span); S=S-S.mean(1,keepdims=True)
            X=self.E[f'X{p}']; Pl=np.vstack([np.zeros((1,20)),S[:-1]]); Pl2=np.vstack([np.zeros((1,20)),Pl[:-1]])
            r=(Pl*X).sum(1)-0.0012*np.abs(Pl-Pl2).sum(1); r[0]=0; out.append(r.mean()/r.std())
        return np.array(out)
M=Mix2(tag); C=M.comps; K=len(C); B=falsify.build(); rng=np.random.default_rng(seed)
PROX={k:np.load(f'cache/gf_{k}.npy') for k in ('occv2','dv3b')}
HARD={k:(np.load(f'cache/gf_{k}.npy'),t) for k,t in (('c5v9',70),('c5v11',70),('c5v13',70),('c5tpersist',65),('c5v12core',62),('c5v10core',62),('c5v4',62),('c5v8',62),('c5tnf',62),('c5talt',62))}
def obj(w):
    e=M.edge(w); s=M.traj(w); (a1,k1),(an,kn),(a2,p2)=falsify.evaluate(s,B)
    ap=min(float(np.degrees(np.arccos(min(1,abs((s*v).sum(1).mean()))))) for v in PROX.values())
    ah=min(float(np.degrees(np.arccos(min(1,abs((s*v).sum(1).mean())))))-t for v,t in HARD.values())
    pen=0.003*(max(0,thr_pair-a2)+max(0,thr_single-a1)+max(0,thr_nov-an)+max(0,thr_prox-ap)+max(0,-ah))
    ap=min(ap,ap if ah>=0 else ap+ah)
    return e.mean()+0.5*e.min()-pen,e,(a1,k1),(an,kn),(a2,p2),ap
starts=[np.ones(K)/K]+[rng.dirichlet(np.ones(K)*0.7) for _ in range(4)]
for f in sys.argv[8:]:
    w0=pickle.load(open(f,'rb')); starts.append(np.array([w0.get(c,0) for c in C]))
res=[(obj(w),w) for w in starts]; (f,w)=max(res,key=lambda x:x[0][0]); fb=f[0]
print('start %.4f mean %.4f'%(fb,f[1].mean()),f[2:],flush=True)
for it in range(iters):
    j=rng.integers(K); w2=w.copy(); mv=rng.choice(['up','down','zero','swap'])
    if mv=='up': w2[j]=w2[j]*1.5+0.02
    elif mv=='down': w2[j]*=0.6
    elif mv=='zero': w2[j]=0
    else: i=rng.integers(K); w2[i],w2[j]=w2[j],w2[i]
    if w2.sum()<=0: continue
    w2=w2/w2.sum(); f2=obj(w2)
    if f2[0]>fb:
        w,fb,f=w2,f2[0],f2
        print(it,'obj %.4f mean %.4f min %.4f'%(fb,f[1].mean(),f[1].min()),'single %.1f %s | nov %.1f %s | pair %.1f %s | prox %.1f'%(f[2][0],f[2][1],f[3][0],f[3][1],f[4][0],f[4][1],f[5]),flush=True)
print('FINAL mean %.4f min %.4f'%(f[1].mean(),f[1].min()),np.round(f[1],4),f[2:])
print({c:round(x,3) for c,x in zip(C,w) if x>0.005})
pickle.dump(dict(zip(C,w)),open(f'runs/mixls6_{tag}_{seed}.pkl','wb'))
