import sys; sys.path.insert(0,'research'); from h12 import *
R=rk
def tsz(x,s=720):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
def mk(B):
    d1=B['d1']; m=d1.mean(1,keepdims=True); f6=B['f6']
    return {'f6':-f6,'f6rel':-(f6-f6.mean(1,keepdims=True)),'df6':-(f6-lag(f6,24)),'f6e':-ewm(f6,168),
            'beta':ewm(dm(d1)*m,720),'mcorr':ewm(d1*m,336)/np.sqrt(ewm(d1*d1,336)*ewm(m*m,336)+1e-14),
            'skew':-ewm(d1**3,720)/np.power(ewm(d1*d1,720)+1e-14,1.5),'f5e':ewm(B['f5s'],168),'af5':-ewm(np.abs(B['f5s']),168),
            'vol':-B['vol'],'idv':-np.sqrt(ewm(dm(d1)**2,168)),'f2':B['f2'],'f4':B['f4'],'m3':s36(B['f1'],3),'m7':s36(B['f1'],7)}
c={}
for nm in ['f6','f6rel','df6','f6e','beta','mcorr','skew','f5e','af5','vol','idv','f2','f4','m3','m7']:
    for w in (336,2000):
        for sg in (1,-1):
            c[f'{"+" if sg>0 else "-"}Z{w}_{nm}']=(lambda nm,w,sg: lambda B: ewm(R(sg*tsz(mk(B)[nm],w)),600))(nm,w,sg)
D=screen(c,show=False); D.to_csv('runs/exp75.csv',index=False)
pd.set_option('display.width',250)
D=D[(D.crowd_min>=68)&(D.v5>=65)]
print(D.sort_values('emean',ascending=False).head(25).to_string(index=False))
