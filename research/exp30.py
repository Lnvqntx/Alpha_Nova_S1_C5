import sys; sys.path.insert(0,'research')
from ev2 import *
v2=sig(V2()); plain=sig({'m2_k0':1,'m3_k0':1})
print('v2 sharpe', round(sharpe(v2),4), 'corr(v2,plain)', round(corr(v2,plain),3))
rows=[]
for k in KEYS:
    S=sig({k:1}); rows.append((k, sharpe(S), corr(S,v2), corr(S,plain)))
    print(f'{k:10s} sh={rows[-1][1]:+.4f} c_v2={rows[-1][2]:+.3f} c_plain={rows[-1][3]:+.3f}', flush=True)
