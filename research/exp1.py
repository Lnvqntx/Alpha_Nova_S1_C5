import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
def sm(S,span): return ewm(S,span)
tests={}
for sp in [24,72,168]:
    tests[f'-F6 ewm{sp}']=lambda F,sp=sp: sm(rank(-F[5]),sp)
    tests[f'-F6raw ewm{sp}']=lambda F,sp=sp: sm(dm(-F[5])/ (np.abs(dm(F[5])).sum(1,keepdims=True)+1e-12),sp)
for m in [4,13,20]:
    tests[f'rawmom{m} ewm72']=lambda F,m=m: sm(rank(mom(F[0],m)),72)
tests['F5 rank ewm72']=lambda F: sm(rank(F[4]),72)
tests['-F5 rank ewm72']=lambda F: sm(rank(-F[4]),72)
tests['-F1 rank ewm72 (36h rev)']=lambda F: sm(rank(-F[0]),72)
for k,f in tests.items(): print(f'{k:28s}', fmt(evaluate(f)), flush=True)
