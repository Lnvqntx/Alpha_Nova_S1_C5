import sys; sys.path.insert(0,'research'); from h12 import *
R=rk
def tsz(x,s=720):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
def U(B): return R(tsz(-B['f6'],2000))+0.5*R(tsz(ewm(dm(B['d1'])*B['d1'].mean(1,keepdims=True),720),168))
def v7core(B):
    f1,f2,f3,f4,f6,f5=B['f1'],B['f2'],B['f3'],B['f4'],B['f6'],B['f5s']; vol=B['vol']; d1=B['d1']
    v720=ewm(d1*d1,720); skew=ewm(d1**3,720)/np.power(v720+1e-14,1.5); mkt=f1.mean(1,keepdims=True); beta=ewm((f1-mkt)*mkt,720)
    f6m=ewm(f6,720); f6z=(f6-f6m)/np.sqrt(ewm((f6-f6m)**2,720)+1e-14)
    rng=R((f3-f4)/vol)+0.5*R(f2-f4)-0.5*R(f1-f3)+0.5*R(f5)-0.5*R(skew)
    carry=-0.5*R(f6)-0.75*R(f6z)+0.25*R(beta)+0.5*R(vol)
    mom=0.5*R(f1/vol)+0.5*R(s36(f1,2))-0.5*R(s36(f1,30))
    return (rng+carry+mom)/3
def ltcore(B):
    f1=B['f1']; m14=s36(f1,14); m30=s36(f1,30); h14=hedge(m14,B['V'],B['ok'],6)
    return 1.25*R(-m30)-0.75*R(-m14)-0.5*R(-h14)
def rngonly(B):
    return R((B['f3']-B['f4'])/B['vol'])+0.5*R(B['f2']-B['f4'])-0.5*R(B['f1']-B['f3'])
c={'U':lambda B: ewm(U(B),600),'v7core':lambda B: ewm(v7core(B),336),'lt':lambda B: ewm(ltcore(B),600),'rng':lambda B: ewm(rngonly(B),600)}
for a in (0.25,0.5,0.75):
    c[f'U+{a}v7']=(lambda a: lambda B: ewm(U(B)+a*v7core(B),600))(a)
    c[f'U+{a}lt']=(lambda a: lambda B: ewm(U(B)+a*ltcore(B)/2,600))(a)
    c[f'U+{a}rng']=(lambda a: lambda B: ewm(U(B)+a*rngonly(B)/2,600))(a)
D=screen(c,show=False); D.to_csv('runs/exp76.csv',index=False)
pd.set_option('display.width',250); print(D.to_string(index=False))
