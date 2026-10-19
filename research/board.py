import numpy as np, pandas as pd, sys; sys.path.insert(0,'research')
from lhcity import lh_gf
_B=None
def board(path='signal_db/season_cities_2026-10-19.parquet'):
    global _B
    if _B is None:
        db=pd.read_parquet(path); C=db[[f'city_dim_{i}' for i in range(19)]].values
        _B=(db.predictor_id.values, C/np.linalg.norm(C,axis=1,keepdims=True), db)
    return _B
def city_report(P, per=31, k=5, shift=0, label=''):
    if shift: P=np.vstack([np.full((shift,P.shape[1]),np.nan),P[:-shift]])
    gf,ok=lh_gf(P,per); g=gf[ok]; B=g.mean(0); c=B/np.linalg.norm(B)
    ids,C,_=board(); a=np.degrees(np.arccos(np.clip(C@c,-1,1))); o=np.argsort(a)
    print(f'{label} rows={ok.sum()} IC={g[:,0].mean():+.4f} conc={np.linalg.norm(B):.3f} nearest:', [(ids[i][7:15],round(a[i],1)) for i in o[:k]])
    return c, a
