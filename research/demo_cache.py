import sys; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import numpy as np
from classeval import load_cls
from data_loader import load_period
for per in sys.argv[1:]:
    d=load_period(per); F=d['features']; T=d['target']; n=len(F); st=max(6000,n-34000)
    cols=sorted(d['returns'].columns,key=lambda c:int(c.split('.')[-1]))
    C=load_cls('demo_engineered.py'); P=np.zeros((n,20))
    # walk-forward in 3 chunks so the demo is trained on the past like the site would
    edges=np.linspace(st,n,4).astype(int)
    for a,b in zip(edges[:-1],edges[1:]):
        m=C(); m.train(F.iloc[:a],T.iloc[:a]); P[a:b]=m.predict(F.iloc[a:b])[cols].values
    np.save(f'cache/demo_pred_{per}.npy',P); print('saved',per,flush=True)
