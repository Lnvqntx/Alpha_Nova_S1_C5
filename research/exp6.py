import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
def city(gf): B=gf.mean(0); return B/np.linalg.norm(B), np.linalg.norm(B)
sigs={'rev36':lambda F: ewm(rank(-F[0]),72), 'rev108':lambda F: ewm(rank(-mom(F[0],3)),72), 'F6':lambda F: ewm(rank(F[5]),72), 'negF5':lambda F: ewm(rank(-np.sign(F[4])*np.log1p(np.abs(F[4]))),72)}
GF={}
for k,f in sigs.items():
    d,ids,ang,gf,r=evaluate_city(f); GF[k]=gf
    a,_=city(gf[:12400]); b,_=city(gf[12400:])
    print(k, fmt(d), 'half-split city angle', round(np.degrees(np.arccos(a@b)),1), flush=True)
ks=list(GF)
for i in range(len(ks)):
    for j in range(i+1,len(ks)):
        a,b=GF[ks[i]],GF[ks[j]]
        print(ks[i],ks[j],'time-avg corr',round(np.mean((a*b).sum(1)),3),'city angle',round(np.degrees(np.arccos(city(a)[0]@city(b)[0])),1))
