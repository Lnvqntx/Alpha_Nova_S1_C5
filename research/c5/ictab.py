"""IC table: each library transform (xs-ranked) vs target, long-history (last ~33k rows) per file + val windows."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
from lib import library, rk, dm
def csc(a,b):
    a=dm(a); b=dm(b); den=np.sqrt((a*a).sum(1)*(b*b).sum(1)); ok=den>1e-12
    return np.where(ok,(a*b).sum(1)/np.where(ok,den,1),np.nan)
rows={}
files=[int(x) for x in sys.argv[1].split(',')]
for p in files:
    z=np.load(f'cache/{p:03d}.npz'); F,T=z['F'],z['T']; n=T.shape[0]; st=max(3000,n-33332)
    L=library(F)
    for k,v in L.items():
        ic=csc(rk(v)[st:n-130],T[st:n-130])
        q=np.array_split(ic[np.isfinite(ic)],4)
        rows.setdefault(k,{})[f'ic{p}']=np.nanmean(ic)
        rows[k][f'q{p}']=''.join('+' if x.mean()>0 else '-' for x in q)
    print('done',p,flush=True)
D=pd.DataFrame(rows).T; ics=[c for c in D.columns if c.startswith('ic')]
D['mean']=D[ics].astype(float).mean(1); D['t']=D['mean']/ (D[ics].astype(float).std(1)/np.sqrt(len(ics))+1e-9)
D=D.sort_values('mean'); pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
D.to_csv('runs/ictab.csv'); print(D.to_string())
