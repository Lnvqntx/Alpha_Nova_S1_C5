"""Which simple signals are consistent with the site's reported nearest angles?
Builds gauge-fixed val-window trajectories of simple feature signals and compares to our cached submissions."""
import sys, numpy as np, pandas as pd, pickle, os; sys.path.insert(0,'.')
from data_loader import load_period
from city_tools import compute_gauge_fixed
REP={'v2':51.79,'v3':62.39,'v5':62.11,'v7':51.35,'v9':50.70,'v11':53.76}
G={n:np.load(f'cache/gf_{n}.npy') for n in REP}
def ewm(a,s): return a if s<=1 else pd.DataFrame(a).ewm(span=s,adjust=True,min_periods=1).mean().values
def rk(a):
    a=np.where(np.isfinite(a),a,0.0); n=a.shape[1]; r=pd.DataFrame(a).rank(axis=1,method='average').values-1; return (r-(n-1)/2)/((n-1)/2)
cache='cache/simple_sig_traj.pkl'
if os.path.exists(cache): T=pickle.load(open(cache,'rb'))
else:
    T={}
    for p in range(1,32):
        d=load_period(f'{p:03d}'); F=d['features']; n=len(F); nv=min(800,int(.2*n))
        cols=sorted(d['returns'].columns,key=lambda c:int(c.split('.')[-1]))
        g={i:F[f'Feature.{i}'][cols].values.astype(float) for i in range(1,7)}
        g={i:np.nan_to_num(v) for i,v in g.items()}
        f5=np.sign(g[5])*np.log1p(np.abs(g[5]))
        d1=np.diff(g[1],axis=0,prepend=g[1][:1]); vol=np.sqrt(ewm(d1*d1,168))+1e-8
        base={'F1':g[1],'F2':g[2],'F3':g[3],'F4':g[4],'F5':f5,'F6':g[6],'F1m2':g[1]-g[2],'F3m4':g[3]-g[4],'F3m4v':(g[3]-g[4])/vol,
              'F1m3':g[1]-g[3],'F1m4':g[1]-g[4],'F2m4':g[2]-g[4],'F1v':g[1]/vol,'vol':vol,'absF5':np.abs(f5)}
        gm=np.load(f'data/train/gauge/{p:03d}.small.gauge.npy')
        for k,v in base.items():
            R=rk(v)
            for s in (1,24,72,168,336,600):
                P=ewm(R,s)[n-nv:]; P=P-P.mean(1,keepdims=True)
                T.setdefault((k,s),[]).append(compute_gauge_fixed(P[:len(gm)],gm[:len(P)]))
        print('period',p,flush=True)
    T={k:np.concatenate(v) for k,v in T.items()}; pickle.dump(T,open(cache,'wb'))
def ang(a,b):
    r=(a*b).sum(1); return np.degrees(np.arccos(np.clip(r.mean(),-1,1)))
rows=[]
for (k,s),X in T.items():
    for sg in (1,-1):
        a={n:ang(sg*X,G[n]) for n in REP}
        viol=sum(max(0,REP[n]-a[n]) for n in REP)          # degrees of violation (should be ~0)
        tight=[n for n in REP if abs(a[n]-REP[n])<3]
        rows.append(dict(sig=f"{'+' if sg>0 else '-'}{k}@{s}",viol=round(viol,1),tight=','.join(tight),**{n:round(a[n],1) for n in REP}))
D=pd.DataFrame(rows)
print('== signals that are TIGHT (within 3 deg) for at least one blocked submission and violate nothing badly')
print(D[(D.tight!='')&(D.viol<3)].sort_values('viol').to_string(index=False))
print('\n== closest simple signals to each blocked submission')
for n in ('v2','v7','v9','v11'):
    print(n, D.sort_values(n).head(4)[['sig',n,'viol']].to_string(index=False,header=False).replace('\n',' | '))
