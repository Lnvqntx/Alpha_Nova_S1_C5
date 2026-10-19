import pandas as pd, numpy as np, sys
d='data/train/'
for p in range(int(sys.argv[1]) if len(sys.argv)>1 else 1,32):
    P=f'{p:03d}'
    F=pd.read_parquet(f'{d}{P}.small.features.parquet'); R=pd.read_parquet(f'{d}{P}.small.returns.parquet'); T=pd.read_parquet(f'{d}{P}.small.target.parquet'); D=pd.read_parquet(f'{d}{P}.small.dispersion.parquet')['dispersion'].values
    tick=sorted(R.columns,key=lambda c:int(c.split('.')[-1]))
    Fa=np.stack([F[f'Feature.{i}'][tick].values for i in range(1,7)])
    np.savez(f'cache/{P}.npz',F=Fa.astype(np.float64),X=R[tick].values,T=T[tick].values,D=D)
    print(P,Fa.shape,flush=True)
