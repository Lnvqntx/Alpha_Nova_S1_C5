import sys; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
from harness import pnl
C={'beta':{'beta':1,'vol':-0.5,'vol720':-0.5,'f5e':0.5,'F6e':-0.5,'F6z':-0.5,'F3m4n':0.25},
   'r_m30':{'r_m30':1.25,'absf5':-0.5,'f5e':-0.5,'F6e':-1.0,'beta':0.5,'r_m14':-0.75,'f5':0.5,'h6_m14':-0.5,'F3m4n':0.5,'F3m4':0.5,'F1m3':-0.5}}
def dm(a): return a-a.mean(1,keepdims=True)
def xc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>0; return float(((a*b).sum(1)[ok]/den[ok]).mean())
def orth(S,B,frac):
    s=dm(S); Bc=np.stack([dm(b) for b in B],-1)
    BtB=np.einsum('tnk,tnl->tkl',Bc,Bc)+1e-9*np.eye(Bc.shape[-1]); Bts=np.einsum('tnk,tn->tk',Bc,s)
    beta=np.linalg.solve(BtB,Bts[...,None])[...,0]; return s-frac*np.einsum('tnk,tk->tn',Bc,beta)
res={}
for p in ('016','020','024','031','008'):
    Z=np.load(f'cache/fb_{p}.npz'); X=Z['X']; n=len(X); st=max(6000,n-34000)
    g=lambda k,sp=600: ewm_np(Z[k].astype(float),sp)[st:]
    flowB=[g('f5'),g('f5e'),g('absf5')]
    refs={m:np.load(f'cache/ref_{m}_{p}.npy') for m in ('v7','v9') if __import__('os').path.exists(f'cache/ref_{m}_{p}.npy')}
    for nm,w in C.items():
        S=sum(c*g(k) for k,c in w.items())
        for frac in (0,0.5,1.0):
            P=orth(S,flowB,frac) if frac else dm(S)
            r,_,_=pnl(P,X[st:]); fl=xc(P,g('f5')+g('f5e'))
            extra={m:round(abs(xc(P,v)),3) for m,v in refs.items()}
            res.setdefault((nm,frac),[]).append((p,round(r.mean()/r.std(),4),round(fl,3),extra))
for k,v in res.items():
    print(k, 'mean sharpe (4 train files)', round(np.mean([x[1] for x in v if x[0]!='008']),4), '| per file', [(x[0],x[1],'flow',x[2],x[3]) for x in v], flush=True)
