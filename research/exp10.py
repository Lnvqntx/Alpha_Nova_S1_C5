import sys; sys.path.insert(0,'research')
from harness import *; from util import *
from model2 import getZ
import numpy as np
# Z cols: 0 rev36 1 rev36l36 2 rev108 3 rev252 4 rev504 5 -F5e24 6 F6 7 rev36/v 8 vol 9 rev*vol 10 rev*F6 11 F3-F4
def run(sel, L=None, span=72, lam=1.0, pos=False):
    R=[];W=[]
    for p in range(1,32):
        F,X,T,D=load(p); n=F.shape[1]; v=nval(n); Z=getZ(p)[...,sel]
        lo=600 if L is None else max(600,n-v-L)
        A=Z[lo:n-v].reshape(-1,len(sel)); y=T[lo:n-v].reshape(-1)
        w=np.linalg.solve(A.T@A+lam*np.eye(len(sel))*len(A)*1e-3,A.T@y)
        if pos: w=np.maximum(w,0)
        W.append(w); S=ewm(Z[n-v-300:]@w,span)[300:]; R.append(pnl(S,X[n-v:])[0])
    r=np.concatenate(R); return round(r.mean()/r.std(),4), np.array(W)
if __name__=='__main__':
  for sel in [[0],[0,2],[0,2,5],[0,2,5,6],[0,1,2,3,4]]:
    sh,W=run(sel); print(sel, sh, 'w mean',W.mean(0).round(4),'frac>0',(W>0).mean(0).round(2), flush=True)
