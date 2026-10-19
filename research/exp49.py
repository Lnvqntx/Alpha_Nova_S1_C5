import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import ewm_np, START, stats
from harness import load, pnl
from lib2 import eigbasis, hedge, rank, ewm
import numpy as np
Z=ff.Z; X=Z['X']
F,_,_,_=load(31); f1=np.nan_to_num(F[0]); f6=np.nan_to_num(F[5])
d1=np.diff(f1,axis=0,prepend=f1[:1]); d1d=d1-d1.mean(1,keepdims=True)
disp=np.sqrt(ewm_np((d1d*d1d).mean(1,keepdims=True),720))[:,0]; sc=1/np.maximum(disp,1e-9); sc=sc/np.median(sc[START:])
V,ok=eigbasis(f1)
def zs(a):
    a=a-a.mean(1,keepdims=True); s=a.std(1,keepdims=True); return np.clip(a/np.where(s>0,s,1),-3,3)
carry_r=-Z['F6e'].astype(float); carry_z=-zs(ewm(f6,168))
vol=Z['vol720'].astype(float); beta=Z['beta'].astype(float)
def show(name,S,span):
    S=ewm_np(S,span); S=S-S.mean(1,keepdims=True)
    print(f'{name:28s} span{span}', *stats(S), '| scaled', stats(S*sc[:,None])[0], flush=True)
for span in [336,720]:
    show('rank carry+vol+beta', carry_r+.5*vol+.5*beta, span)
    show('z carry+vol+beta', carry_z/1.0+.5*vol+.5*beta, span)
    for k in [2,4,6]:
        h=hedge(carry_r+.5*vol+.5*beta, V, ok, k); show(f'hedged k{k} rank blend', rank(h), span)
        hc=rank(hedge(carry_r,V,ok,k)); show(f'hedged-carry k{k} +vol+beta', hc+.5*vol+.5*beta, span)
