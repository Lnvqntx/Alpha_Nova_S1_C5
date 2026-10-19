"""Do long-horizon return signals fit the site's reported nearest angles (incl. v12 at 50.03)?"""
import sys, numpy as np; sys.path.insert(0,'research'); import h12
from h12 import *
REP={'v2':51.79,'v3':62.39,'v5':62.11,'v7':51.35,'v9':50.70,'v11':53.76,'v12':50.03}
G={n:np.load(f'cache/gf_{n}.npy') for n in REP}
c={}
for m in (7,14,20,30,40,60):
    for sp in (1,168,600):
        c[f'-m{m}@{sp}']=(lambda m,sp: lambda B: ewm(rk(-s36(B['f1'],m)),sp))(m,sp)
c['-m30+m14']=lambda B: ewm(rk(-s36(B['f1'],30))+rk(s36(B['f1'],14)),168)
c['-(m30-m14)']=lambda B: ewm(rk(-(s36(B['f1'],30)-s36(B['f1'],14))),168)
c['zf6']=lambda B: ewm(rk(h12_tsz(-B['f6'])),600) if False else ewm(rk(-B['f6']),600)
for n,fn in c.items():
    gf,_=h12.traj(fn)
    a={k:np.degrees(np.arccos(np.clip(abs((gf*v).sum(1).mean()),-1,1))) for k,v in G.items()}
    viol=sum(max(0,REP[k]-a[k]) for k in REP)
    print(f'{n:12s} viol {viol:5.1f} | '+' '.join(f'{k}:{a[k]:.1f}' for k in REP), flush=True)
