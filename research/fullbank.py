"""Causal feature bank over a whole file (for full-history research). Saves cache/fb_{per}.npz"""
import sys; sys.path.insert(0,'research')
import numpy as np, pandas as pd
from harness import load
from lib2 import rank, ewm, lag, s36, eigbasis, hedge
def build(F):
    f1=np.nan_to_num(F[0]); f2=np.nan_to_num(F[1]); f3=np.nan_to_num(F[2]); f4=np.nan_to_num(F[3])
    f5=np.sign(F[4])*np.log1p(np.abs(np.nan_to_num(F[4]))); f6=np.nan_to_num(F[5])
    d1=np.diff(f1,axis=0,prepend=f1[:1]); vol=np.sqrt(ewm(d1*d1,168)).clip(1e-8); vol720=np.sqrt(ewm(d1*d1,720)).clip(1e-8)
    V,ok=eigbasis(f1)
    B={}
    for nm,a in {'m1':f1,'m2':s36(f1,2),'m3':s36(f1,3),'m7':s36(f1,7),'m14':s36(f1,14),'m30':s36(f1,30),'m1v':f1/vol}.items():
        B['r_'+nm]=rank(-a)
        B['h6_'+nm]=rank(-hedge(a,V,ok,6))
    B.update({'F6':rank(f6),'F6e':rank(ewm(f6,168)),'dF6':rank(f6-np.nan_to_num(lag(f6,168))),'F6z':rank((f6-ewm(f6,720))/np.sqrt(ewm((f6-ewm(f6,720))**2,720)+1e-14)),
      'f5':rank(f5),'f5e':rank(ewm(f5,72)),'absf5':rank(ewm(np.abs(f5),72)),
      'vol':rank(vol),'vol720':rank(vol720),'volr':rank(vol/vol720),
      'F3m4':rank(f3-f4),'F1m3':rank(f1-f3),'F2m4':rank(f2-f4),'F1m2':rank(f1-f2),'F3m4n':rank((f3-f4)/vol),
      'beta':rank(ewm((f1-f1.mean(1,keepdims=True))*(f1.mean(1,keepdims=True)),720)),
      'skew':rank(ewm(d1**3,720)/np.power(ewm(d1*d1,720)+1e-14,1.5)),
      'mkt_corr':rank(ewm(d1*d1.mean(1,keepdims=True),720)/(np.sqrt(ewm(d1*d1,720)*ewm(d1.mean(1,keepdims=True)**2,720))+1e-14)),
    })
    return B
if __name__=='__main__':
    per=int(sys.argv[1]) if len(sys.argv)>1 else 31
    F,X,T,D=load(per); B=build(F)
    np.savez_compressed(f'cache/fb_{per:03d}.npz', X=X, T=T, **{k:v.astype(np.float32) for k,v in B.items()})
    print('saved', len(B), flush=True)
