"""Blend search over uncrowded pieces; validated crowd (no beta-z). Holdout 008 not used for selection."""
import sys, itertools; sys.path.insert(0,'research'); from h12 import *
R=rk
def tsz(x,s):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
PC={}
def P(B):
    k=id(B)
    if k not in PC:
        f1=B['f1']; V,ok=B['V'],B['ok']
        PC[k]={'lt':0.5*(1.25*R(-s36(f1,30))-0.75*R(-s36(f1,14))-0.5*R(-hedge(s36(f1,14),V,ok,6))),
               'hlt':0.5*(1.25*R(-hedge(s36(f1,30),V,ok,6))-0.75*R(-hedge(s36(f1,14),V,ok,6))),
               'm60':R(-s36(f1,60)),'zb':R(tsz(ewm(dm(B['d1'])*B['d1'].mean(1,keepdims=True),720),168)),
               'h60':R(-hedge(s36(f1,60),V,ok,6))}
    return PC[k]
grid=[]
for wl in (0,0.5,1):
    for wh in (0,0.5,1):
        for wm in (0,0.5,1):
            for wz in (0,0.25,0.5):
                for wh60 in (0,0.5):
                    if wl+wh+wm+wh60==0: continue
                    grid.append((wl,wh,wm,wz,wh60))
c={}
for w in grid:
    for sp in (600,1000):
        c[f'{w}@{sp}']=(lambda w,sp: lambda B: ewm(sum(wi*P(B)[n] for wi,n in zip(w,['lt','hlt','m60','zb','h60'])),sp))(w,sp)
D=screen(c,show=False); D.to_csv('runs/exp81.csv',index=False)
E=D[(D.crowd_min>=72)&(D.v5>=65)].copy(); E['min3']=E[['e031','e016','e024']].min(1)
pd.set_option('display.width',250); print(len(D),'tested;',len(E),'pass novelty rule'); print(E.sort_values('emean',ascending=False).head(20).to_string(index=False))
