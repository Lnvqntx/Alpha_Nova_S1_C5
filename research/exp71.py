import sys; sys.path.insert(0,'research'); from h12 import *
R=rk
P={'rev':lambda B:-B['f1']/B['vol'],'f5':lambda B:B['f5s'],'f6':lambda B:-B['f6'],'vol':lambda B:B['vol'],'rng':lambda B:B['f3']-B['f4'],
   'pos':lambda B:B['f1']-B['f3'],'lo':lambda B:B['f1']-B['f4'],'f1':lambda B:B['f1']}
c={}
def X(a,b,s,sg=-1): return lambda B: ewm(R(sg*R(P[a](B))*R(P[b](B))),s)
for a,b in [('vol','pos'),('f6','pos'),('f6','rng'),('rev','pos'),('f5','pos'),('f5','f6'),('rev','rng'),('vol','rng'),('vol','lo'),('f6','lo'),('rev','vol')]:
    for s in (168,336,600):
        c[f'-{a}*{b}@{s}']=X(a,b,s)
def SQ(a,s,sg=-1): return lambda B: ewm(R(sg*R(P[a](B))**2),s)
for a in P:
    c[f'-sq_{a}@336']=SQ(a,336); c[f'+sq_{a}@336']=SQ(a,336,1)
D=screen(c,show=False); D.to_csv('runs/exp71.csv',index=False)
pd.set_option('display.width',250); print(D.sort_values('emean',ascending=False).to_string(index=False))
