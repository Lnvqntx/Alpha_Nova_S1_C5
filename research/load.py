import numpy as np, pandas as pd
def load(p='031', d='data/train/'):
    F=pd.read_parquet(f'{d}{p}.small.features.parquet'); R=pd.read_parquet(f'{d}{p}.small.returns.parquet'); T=pd.read_parquet(f'{d}{p}.small.target.parquet')
    tick=sorted(R.columns,key=lambda c:int(c.split('.')[-1]))
    G={i:F[f'Feature.{i}'][tick].values for i in range(1,7)}
    return G, R[tick].values, T[tick].values, tick
