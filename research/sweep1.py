import sys; sys.path.insert(0,'research')
from classeval import run
P='submissions/hedged_reversal_v1.py'
for params in [dict(shrink=1.0), dict(shrink=0.0), dict(fit_rows=3000), dict(fit_rows=12000), dict(win=360), dict(span=64), dict(span=128), dict(k=6), dict(k=10)]:
    print(params, 'gen',round(run(P,0,params=params),4), 'nogen', round(run(P,0,params=params,gen=False),4), flush=True)
