"""Head-to-head under identical full-history walk-forward: net/gross Sharpe, cost drag, turnover, max drawdown, thirds."""
import sys, numpy as np; sys.path.insert(0,'.'); sys.path.insert(0,'research')
from fullwf import run
from harness import pnl
files=sys.argv[2].split(',') if len(sys.argv)>2 else ['031','016','008','024']
for p in files:
    n=len(np.load(f'cache/{p}.npz')['X']); st=max(6000,n-34000); X=np.load(f'cache/{p}.npz')['X'][st:]
    sv=[]; r=run(sys.argv[1],{},per=p,start=st,retrain_every=3,save=sv); P=np.concatenate(sv)[:len(X)]
    P=P-P.mean(1,keepdims=True); net,g,c=pnl(P,X[:len(P)])
    l1=np.abs(P).sum(1).mean(); to=np.abs(np.diff(P,axis=0)).sum(1).mean()
    eq=np.cumsum(net)/ (net.std()*np.sqrt(len(net))); dd=(eq-np.maximum.accumulate(eq)).min()
    print(f"{sys.argv[1].split('/')[-1]:24s} {p} net {net.mean()/net.std():.4f} gross {g.mean()/g.std():.4f} cost/gross {c.sum()/max(g.sum(),1e-12):6.1%} "
          f"turnover/h {to/l1:.4f} (full book every {l1/to/24:5.1f} d) maxDD(z) {dd:.2f}", flush=True)
