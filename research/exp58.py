import sys, json; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
from harness import pnl
w=json.load(open('runs/exp56_w.json'))
FILES=(16,20,24,31,8)
def orth(S,B,frac):
    s=S-S.mean(1,keepdims=True); Bc=B-B.mean(1,keepdims=True)
    BtB=np.einsum('tnk,tnl->tkl',Bc,Bc)+1e-9*np.eye(Bc.shape[-1]); Bts=np.einsum('tnk,tn->tk',Bc,s)
    beta=np.linalg.solve(BtB,Bts[...,None])[...,0]; return s-frac*np.einsum('tnk,tk->tn',Bc,beta)
cache={}
for p in FILES:
    Z=np.load(f'cache/fb_{p:03d}.npz'); X=Z['X']; n=len(X); st=max(6000,n-34000)
    S=sum(c*ewm_np(Z[k].astype(float),336) for k,c in w.items() if c)
    dem=[]
    for k,sg in [('F6',1),('r_m1',-1),('F1m2',1),('F3m4',1),('F1m3',1),('f5',1)]:
        a=sg*Z[k].astype(float); dem.append(ewm_np(a,120)-ewm_np(a,2000))
    B=np.stack(dem,-1); cache[p]=(S,B,X,st)
    print('loaded',p,flush=True)
for frac in [0,0.5,0.75,1.0]:
    res=[];cd=[]
    for p,(S,B,X,st) in cache.items():
        R=orth(S,B,frac) if frac else S-S.mean(1,keepdims=True)
        r,g,c=pnl(R[st:],X[st:]); res.append(r.mean()/r.std())
        demo_proxy=B.sum(-1)  # crude
        a=R[st:]; b=S[st:]-S[st:].mean(1,keepdims=True)
        cd.append(np.mean((a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1)+1e-18)))
    print('frac',frac,'sharpe by file',np.round(res,4),'mean',round(np.mean(res[:4]),4),'holdout008',round(res[4],4),'corr w/ original',np.round(np.mean(cd),3),flush=True)
