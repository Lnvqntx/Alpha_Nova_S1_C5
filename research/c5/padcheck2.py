"""Stricter row-position check: many windows, several pad sizes, with and without history."""
import sys, numpy as np; sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
C=load_cls(sys.argv[1]); d=load_period('031'); F=d['features']; T=d['target']; n=len(F); ntr=n-800
worst=0
for gen in (False,True):
    m=C()
    if gen: m.generate_features(F)
    m.train(F.iloc[:ntr],T.iloc[:ntr])
    for a in (26000,33000,40000,45000,ntr):
        b=min(n,a+800)
        P1=m.predict(F.iloc[a-9000:b]).loc[a:b-1].values
        for pad in (3000,7777,12000):
            P2=m.predict(F.iloc[a-9000-pad:min(n,b+pad)]).loc[a:b-1].values
            rel=np.abs(P1-P2).max()/np.abs(P1).max(); worst=max(worst,rel)
            if rel>1e-9: print('gen',gen,'hours',a,'pad',pad,'rel %.2e'%rel,'sign agree %.6f'%np.mean(np.sign(P1)==np.sign(P2)))
print('WORST rel diff %.2e'%worst)
