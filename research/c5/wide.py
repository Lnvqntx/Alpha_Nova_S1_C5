import sys, numpy as np, pandas as pd, gc; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
import scr, nov, crowd5; from lib import rk, ewm
from gen import gen
G=gen(); stage=sys.argv[1]
if stage=='1':
    scr.FILES=[31,16]; rows=[]
    for k,f in G.items():
        try: ic,sh,gr=scr.edge(lambda L,f=f: rk(f(L)), sp=24)
        except Exception as e: print('ERR',k,e); continue
        rows.append(dict(sig=k,ic=np.mean(ic),sh0=sh[0],sh1=sh[1],g=np.mean(gr))); print(k, np.round(ic,4), np.round(sh,4), flush=True)
        for p in scr._D: 
            L=scr._D[p][0]; [L.pop(x) for x in list(L.keys())]; L.__dict__.pop('_pc',None)
        gc.collect()
    pd.DataFrame(rows).to_csv('runs/wide1.csv',index=False)
