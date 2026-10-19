import sys, itertools; sys.path.insert(0,'research'); from h12 import *
R=rk
def tsz(x,s=720):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
comp={'zf6':lambda B: R(tsz(-B['f6'],2000)),
      'zb':lambda B: R(tsz(ewm(dm(B['d1'])*B['d1'].mean(1,keepdims=True),720),168)),
      'zv':lambda B: R(-tsz(B['vol'],168)),
      'zm':lambda B: 0.5*(R(tsz(s36(B['f1'],14),2000))+R(-tsz(s36(B['f1'],30),168)))}
# precompute components per window to speed up
import h12
cacheC={}
def comps(B):
    k=id(B)
    if k not in cacheC: cacheC[k]={n:f(B) for n,f in comp.items()}
    return cacheC[k]
c={}
for w in [(1,1,0,0),(1,1,0.5,0),(1,1,0,0.5),(1,1,0.5,0.5),(1,0.5,0,0),(1,0.5,0.5,0.5),(1,1,1,1),(0.5,1,0,0)]:
    for sp in (336,600,1000):
        c[f'w{w}@{sp}']=(lambda w,sp: lambda B: ewm(sum(wi*comps(B)[n] for wi,n in zip(w,comp)),sp))(w,sp)
D=screen(c,show=False); D.to_csv('runs/exp74.csv',index=False)
D['min3']=D[['e031','e016','e024']].min(1)
pd.set_option('display.width',250); print(D.sort_values('emean',ascending=False).to_string(index=False))
