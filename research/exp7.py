import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
def orth(S,Bs):
    S=dm(S).copy(); 
    for t in range(0):pass
    Bm=np.stack([dm(b) for b in Bs],-1)  # T,N,k
    # per-row least squares
    BtB=np.einsum('tnk,tnl->tkl',Bm,Bm)+1e-9*np.eye(Bm.shape[-1]); BtS=np.einsum('tnk,tn->tk',Bm,S)
    beta=np.linalg.solve(BtB,BtS[...,None])[...,0]
    return S-np.einsum('tnk,tk->tn',Bm,beta)
def slog(a): return np.sign(a)*np.log1p(np.abs(a))
def d1(F): return np.diff(F[0],axis=0,prepend=F[0][:1])
def vol(F,sp=168): x=d1(F); return np.sqrt(ewm(x*x,sp))
C={
 'F6':lambda F: rank(F[5]), 'F6_z':lambda F: rank((F[5]-ewm(F[5],720))/np.sqrt(ewm((F[5]-ewm(F[5],720))**2,720)+1e-12)),
 'dF6_72':lambda F: rank(F[5]-lagged(F[5],72)),
 'negF5':lambda F: rank(-ewm(slog(F[4]),24)), 'negF5e72':lambda F: rank(-ewm(slog(F[4]),72)),
 'absF5':lambda F: rank(ewm(np.abs(slog(F[4])),72)),
 'vol':lambda F: rank(vol(F)), 'lowvol':lambda F: rank(-vol(F,720)),
 'range':lambda F: rank(F[2]-F[3]), 'pos_in_range':lambda F: rank((F[0]-F[3])/((F[2]-F[3])+1e-9)),
 'F2-F3':lambda F: rank(F[1]-F[2]), 'F1-F4':lambda F: rank(F[0]-F[3]),
 'bigmove_rev':lambda F: -rank(F[0])*(np.abs(rank(F[0]))>0.6),
 'rev36xF5':lambda F: -rank(F[0])*rank(ewm(np.abs(slog(F[4])),24)),
 'mom720':lambda F: rank(mom(F[0],20)), 'mom1440':lambda F: rank(mom(F[0],40)),
 'rev36_l72':lambda F: rank(-lagged(F[0],72)),
}
base=lambda F: [rank(-F[0]), rank(-mom(F[0],3))]
for k,f in C.items():
    e=evaluate(lambda F,f=f: ewm(orth(f(F),base(F)),72))
    print(f'{k:14s}', fmt(e), flush=True)
