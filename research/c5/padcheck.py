"""Site-style row-position check: same hours, frame padded before/after; compared hours keep >= 1 year history."""
import sys, numpy as np; sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
C=load_cls(sys.argv[1]); d=load_period('031'); F=d['features']; T=d['target']; n=len(F); ntr=n-800
for gen in (False, True):
    m=C()
    if gen: m.generate_features(F)
    m.train(F.iloc[:ntr],T.iloc[:ntr])
    for a,b,pa,pb in [(30000,31000,20000,33000),(40000,40800,30000,42000),(ntr,n,ntr-12000,n)]:
        P1=m.predict(F.iloc[a-9000:b]).loc[a:b-1].values; P2=m.predict(F.iloc[pa-9000:pb]).loc[a:b-1].values
        dirn=np.mean(np.sign(P1)==np.sign(P2)); rel=np.abs(P1-P2).max()/np.abs(P1).max()
        print('gen',gen,'hours',a,b,'max rel diff %.2e'%rel,'sign agree %.6f'%dirn)
