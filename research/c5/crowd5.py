"""Simple one-transform crowd (both signs via |cos|) -> val-window trajectories cache/crowd5.pkl"""
import sys, os, pickle, numpy as np; sys.path.insert(0,'research/c5')
import nov; from lib import rk, ewm, dm, s36, lag, tsz
OUT='cache/crowd5.pkl'
def defs():
    D={}
    B=lambda L: L.B
    base={
     'vol':lambda L: L.B['vol'], 'vol720':lambda L: L['vol_720'], 'r36':lambda L: L.B['r36'],
     'r36v':lambda L: L.B['r36']/L.B['vol'], 'fund':lambda L: L.B['fund'], 'f5':lambda L: L.B['f5'],
     'rng':lambda L: L.B['rng']/L.B['vol'], 'hi':lambda L: L.B['hi'], 'lo':lambda L: L.B['lo'],
     'f1mf3':lambda L: L.B['r36']-L.B['hi'], 'f1mf4':lambda L: L.B['r36']-L.B['lo'],
     'kurt':lambda L: L['kurt_720'], 'skew':lambda L: L['skew_720'], 'corrmkt':lambda L: L['corrmkt_720'],
     'ivol':lambda L: L['ivol_720'],
     'betah720':lambda L: (lambda d: ewm(dm(d)*d.mean(1,keepdims=True),720)/(ewm(d.mean(1,keepdims=True)**2,720)+1e-14))(L.B['d1']),
     'beta36_168':lambda L: L['beta36_168'],
    }
    for m in (2,3,7,14,30,60,90): base[f'mom{m}']=(lambda m: lambda L: L[f'mom_{m}'])(m)
    for k,f in base.items():
        for sp in (1,72,336,1000): D[f'{k}@{sp}']=(lambda f,sp: lambda L: ewm(rk(f(L)),sp))(f,sp)
    for k in ('fund','vol','r36','f5','rng'):
        for w in (720,2000): D[f'Z{w}_{k}@168']=(lambda k,w: lambda L: ewm(rk(tsz(base[k](L),w)),168))(k,w)
    return D
def build():
    T={}
    for k,f in defs().items():
        gf,vs=nov.traj(f); T[k]=gf.astype(np.float32)
    pickle.dump(T,open(OUT,'wb')); return T
def load():
    return pickle.load(open(OUT,'rb')) if os.path.exists(OUT) else build()
def near(gf, T, k=5):
    a={n:float(np.degrees(np.arccos(min(1.0,abs(float((gf*v).sum(1).mean())))))) for n,v in T.items()}
    o=sorted(a,key=a.get); return [(n,round(a[n],1)) for n in o[:k]]
if __name__=='__main__':
    T=load(); print(len(T),'crowd members')
    for name in sys.argv[1:]:
        g=np.load(f'cache/gf_{name}.npy'); print(name, near(g,T,8))
