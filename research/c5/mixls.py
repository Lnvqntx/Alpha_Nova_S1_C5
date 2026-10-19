"""Local search over mixture weights: maximize mean+0.5*min Sharpe subject to min angle >= thr (penalty)."""
import sys, pickle, numpy as np; sys.path.insert(0,'research/c5')
from mixopt import Mix
tag=sys.argv[1]; thr=float(sys.argv[2]); iters=int(sys.argv[3]); seed=int(sys.argv[4]) if len(sys.argv)>4 else 0
M=Mix(tag); C=M.comps; K=len(C); rng=np.random.default_rng(seed)
def obj(w):
    e,amin,k,_=M.evaluate(w); pen=max(0,thr-amin)*0.003
    return e.mean()+0.5*e.min()-pen, e, amin, k
starts=[np.ones(K)/K]
if len(sys.argv)>5:
    w0=pickle.load(open(sys.argv[5],'rb')); starts.append(np.array([w0.get(c,0) for c in C]))
for _ in range(6): starts.append(rng.dirichlet(np.ones(K)*0.7))
best=None
for w0 in starts:
    f=obj(w0)
    if best is None or f[0]>best[0]: best=(f[0],w0,f)
print('start best',round(best[0],4),round(best[2][1].mean(),4),round(best[2][2],1),best[2][3],flush=True)
w=best[1].copy(); fb=best[0]
for it in range(iters):
    j=rng.integers(K); w2=w.copy()
    move=rng.choice(['up','down','zero','swap'])
    if move=='up': w2[j]=w2[j]*1.5+0.02
    elif move=='down': w2[j]*=0.6
    elif move=='zero': w2[j]=0
    else: i=rng.integers(K); w2[i],w2[j]=w2[j],w2[i]
    if w2.sum()<=0: continue
    w2=w2/w2.sum(); f=obj(w2)
    if f[0]>fb: w,fb=w2,f[0]; print(it,'obj %.4f mean %.4f min %.4f amin %.1f %s'%(fb,f[1].mean(),f[1].min(),f[2],f[3]),flush=True)
e,amin,k,a=M.evaluate(w)
print('FINAL mean %.4f min %.4f files %s amin %.1f %s'%(e.mean(),e.min(),np.round(e,4),amin,k))
print({c:round(x,3) for c,x in zip(C,w) if x>0.005})
near=sorted(a.items(),key=lambda x:x[1])[:8]; print([(n,round(v,1)) for n,v in near])
pickle.dump(dict(zip(C,w)),open(f'runs/mixls_{tag}_{int(thr)}_{seed}.pkl','wb'))
