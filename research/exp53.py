import sys; sys.path.insert(0,'research')
import numpy as np
from fastfull import ewm_np
from harness import pnl
B={p:np.load(f'cache/fb_{p:03d}.npz') for p in (16,24,31)}
keys=[k for k in B[31].files if k not in ('X','T')]
print('feature    gross Sharpe (span168) in files 016 / 024 / 031   | net')
for k in keys:
    g=[];nn=[]
    for p,Z in B.items():
        X=Z['X']; n=len(X); st=max(6000,n-34000); S=ewm_np(Z[k].astype(float),168); S=S-S.mean(1,keepdims=True)
        r,gg,c=pnl(S[st:],X[st:]); g.append(gg.mean()/gg.std()); nn.append(r.mean()/r.std())
    flag='  <== consistent' if (all(x>0.003 for x in g) or all(x<-0.003 for x in g)) else ''
    print(f'{k:10s}', ' '.join(f'{x:+.4f}' for x in g), ' | ', ' '.join(f'{x:+.4f}' for x in nn), flag, flush=True)
