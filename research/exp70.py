import sys; sys.path.insert(0,'research'); from h12 import *
import time
S=336
def R(x): return rk(x)
c={}
c['sanity_vol']=lambda B: ewm(R(B['vol']),168)
c['sanity_hrev']=lambda B: ewm(R(-hedge(s36(B['f1'],2),B['V'],B['ok'],6)),336)
# A. factor-hedged features
for nm,f in [('f6',lambda B:-ewm(B['f6'],168)),('f5',lambda B:ewm(B['f5s'],72)),('vol',lambda B:B['vol']),
             ('m14',lambda B:s36(B['f1'],14)),('m30',lambda B:-s36(B['f1'],30)),('rng',lambda B:(B['f3']-B['f4'])/B['vol'])]:
    for k in (3,6):
        c[f'H{k}_{nm}']=(lambda f,k: lambda B: ewm(R(hedge(f(B),B['V'],B['ok'],k)),S))(f,k)
# C. own-history z-scores (time-series normalised), then ranked
def tsz(x,s=720):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
for nm,f in [('f6',lambda B:-B['f6']),('f5',lambda B:B['f5s']),('volr',lambda B:-B['vol']),('rng',lambda B:B['f3']-B['f4']),('f1',lambda B:-B['f1'])]:
    c[f'Z_{nm}']=(lambda f: lambda B: ewm(R(tsz(f(B))),S))(f)
# B. interactions
P={'rev':lambda B:-B['f1']/B['vol'],'f5':lambda B:B['f5s'],'f6':lambda B:-B['f6'],'vol':lambda B:B['vol'],'rng':lambda B:B['f3']-B['f4'],'pos':lambda B:B['f1']-B['f3']}
ks=list(P)
for i in range(len(ks)):
    for j in range(i+1,len(ks)):
        a,b=ks[i],ks[j]
        c[f'X_{a}*{b}']=(lambda a,b: lambda B: ewm(R(R(P[a](B))*R(P[b](B))),S))(a,b)
# D. lead-lag: response to lagged market
def leadlag(B,k=6,s=720):
    m=B['d1'].mean(1,keepdims=True); ml=lag(m,k)
    beta=ewm(dm(B['d1'])*ml,s)/ (ewm(ml*ml,s)+1e-14)
    return beta*ewm(B['d1'].mean(1,keepdims=True),24)
for k in (1,6,24):
    c[f'LL{k}']=(lambda k: lambda B: ewm(R(leadlag(B,k)),S))(k)
t=time.time(); D=screen(c); print('secs',round(time.time()-t))
D.to_csv('runs/exp70.csv',index=False)
