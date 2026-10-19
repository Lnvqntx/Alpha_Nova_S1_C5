import sys; sys.path.insert(0,'research')
from fast import *
odd=range(0,31,2); even=range(1,31,2)
print('univariate (span96): name  net gross cost | net odd | net even')
for k in NAMES:
    w=W(**{k:1}); a=score(w); print(f'{k:10s}', np.round(a,4), round(score(w,periods=odd)[0],4), round(score(w,periods=even)[0],4), flush=True)
