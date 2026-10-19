import sys; sys.path.insert(0,'research'); from h12 import *
R=rk
def tsz(x,s=720):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
P={'f6':lambda B:-B['f6'],'f5':lambda B:B['f5s'],'vol':lambda B:-B['vol'],'rng':lambda B:B['f3']-B['f4'],'f1':lambda B:-B['f1'],
   'pos':lambda B:B['f1']-B['f3'],'lo':lambda B:B['f1']-B['f4'],'m14':lambda B:s36(B['f1'],14),'m30':lambda B:-s36(B['f1'],30),
   'beta':lambda B:ewm(dm(B['d1'])*B['d1'].mean(1,keepdims=True),720),'af5':lambda B:np.abs(B['f5s'])}
c={}
for nm in P:
    for w in (168,720,2000):
        for sg in (1,-1):
            c[f'{"+" if sg>0 else "-"}Z{w}_{nm}']=(lambda f,w,sg: lambda B: ewm(R(sg*tsz(f(B),w)),336))(P[nm],w,sg)
D=screen(c,show=False); D.to_csv('runs/exp72.csv',index=False)
pd.set_option('display.width',250)
D=D[D.name.str.startswith('+')|True]
print(D.sort_values('emean',ascending=False).head(30).to_string(index=False))
