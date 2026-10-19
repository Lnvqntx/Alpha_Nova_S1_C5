"""Own-history (per-asset rolling z-score) crowd vs site verdicts; and v12 decomposition."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,'research'); import h12
from h12 import *
REP={'v2':51.79,'v3':62.39,'v5':62.11,'v7':51.35,'v9':50.70,'v11':53.76,'v12':50.03}
G={n:np.load(f'cache/gf_{n}.npy') for n in REP}
def tsz(x,s):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
base={'f1':lambda B:B['f1'],'f2':lambda B:B['f2'],'f3':lambda B:B['f3'],'f4':lambda B:B['f4'],'f5':lambda B:B['f5s'],'f6':lambda B:B['f6'],
      'vol':lambda B:B['vol'],'beta':lambda B:ewm(dm(B['d1'])*B['d1'].mean(1,keepdims=True),720)}
c={}
for nm,f in base.items():
    for w in (168,720,2000):
        for sp in (1,168,600):
            c[f'Z{w}_{nm}@{sp}']=(lambda f,w,sp: lambda B: ewm(rk(tsz(f(B),w)),sp))(f,w,sp)
# v12 parts
c['part_zf6']=lambda B: ewm(rk(tsz(-B['f6'],2000)),600)
c['part_zb']=lambda B: ewm(rk(tsz(ewm(dm(B['d1'])*B['d1'].mean(1,keepdims=True),720),168)),600)
c['part_lt']=lambda B: ewm(0.5*(1.25*rk(-s36(B['f1'],30))-0.75*rk(-s36(B['f1'],14))-0.5*rk(-hedge(s36(B['f1'],14),B['V'],B['ok'],6))),600)
rows=[]
for n,fn in c.items():
    gf,vs=h12.traj(fn)
    a={k:float(np.degrees(np.arccos(abs(np.clip((gf*v).sum(1).mean(),-1,1))))) for k,v in G.items()}
    viol=sum(max(0,REP[k]-a[k]) for k in REP); tight=[k for k in REP if abs(a[k]-REP[k])<4]
    rows.append(dict(sig=n,viol=round(viol,1),tight=','.join(tight),**{k:round(a[k],1) for k in REP}))
D=pd.DataFrame(rows); D.to_csv('runs/crowd3.csv',index=False)
pd.set_option('display.width',250)
print(D[D.sig.str.startswith('part')].to_string(index=False))
print(D.sort_values('v12').head(15).to_string(index=False))
