"""Walk-forward learned weights over source ranks (ridge / nnls), vs equal weight. vol-targeted, span-smoothed."""
import sys, numpy as np; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
import scr; from src import SRC; from lib import ewm, dm, rk
from harness import pnl
from scipy.optimize import nnls
def disp(L,W=168): d=L.B['d1']; return np.sqrt(ewm((dm(d)**2).mean(1,keepdims=True),W))+1e-9
def run(keys, files, mode='ridge', lam=1.0, step=2190, stride=4, sp=24, shrink=0.0):
    out=[]
    for p in files:
        L,X,T=scr.data(p,None); n=len(T); st=max(4000,n-33332)
        A=np.stack([SRC[k](L) for k in keys],-1).astype(np.float64)   # (n,20,K)
        W=np.zeros((n,len(keys)))
        for s in range(st,n,step):
            e=min(n,s+step); tr=np.arange(2500,s-130,stride)
            a=A[tr].reshape(-1,len(keys)); y=np.nan_to_num(T[tr]).reshape(-1)
            if mode=='ridge': w=np.linalg.solve(a.T@a+lam*len(y)*np.eye(len(keys))/100,a.T@y)
            elif mode=='nnls': w,_=nnls(a,y)
            else: w=np.ones(len(keys))
            w=w/np.abs(w).sum(); w=(1-shrink)*w+shrink*np.ones(len(keys))/len(keys)
            W[s:e]=w
        S=np.einsum('tnk,tk->tn',A,W); S=ewm(S,sp)/disp(L); S[:st]=0
        r,g,c=pnl(S[st:],X[st:]); out.append(r.mean()/r.std())
        if p==files[0]: print('   weights last block',dict(zip(keys,np.round(W[-1],3))))
    return np.round(out,4), round(float(np.mean(out)),4)
if __name__=='__main__':
    keys=['acsign','beta36','mom14','negkurt','xlead','xfollow','cov36','lo336','negfund']
    for files,lab in [([31,16,24,8],'select'),([12,20,27,4],'HOLDOUT')]:
        print('=====',lab)
        for mode,lam,sh in [('eq',0,0),('ridge',1,0),('ridge',10,0),('nnls',0,0),('nnls',0,0.5)]:
            print(mode,lam,sh, run(keys[:6] if mode=='eq' else keys, files, mode, lam, shrink=sh), flush=True)
        scr._D.clear()
