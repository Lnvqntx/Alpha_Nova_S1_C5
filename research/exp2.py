import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
import numpy as np
def vol(F,sp=168):
    d=np.diff(F[0],axis=0,prepend=F[0][:1]); return np.sqrt(ewm(d*d,sp))
B={
 'r36':lambda F: F[0], 'r36_l36':lambda F: lagged(F[0],36), 'r36_l72':lambda F: lagged(F[0],72),
 'r108':lambda F: mom(F[0],3), 'r252':lambda F: mom(F[0],7), 'r504':lambda F: mom(F[0],14),
 'F2':lambda F:F[1],'F3':lambda F:F[2],'F4':lambda F:F[3],
 'F1-F2':lambda F:F[0]-F[1],'F3-F4':lambda F:F[2]-F[3],'F1-F3':lambda F:F[0]-F[2],'F1-F4':lambda F:F[0]-F[3],
 'F5':lambda F:F[4],'F5e24':lambda F:ewm(np.sign(F[4])*np.log1p(np.abs(F[4])),24),
 'F6':lambda F:F[5],'dF6_24':lambda F:F[5]-lagged(F[5],24),'dF6_168':lambda F:F[5]-lagged(F[5],168),
 'vol168':vol,'vol24':lambda F: vol(F,24),
 'r36/vol':lambda F: F[0]/vol(F).clip(1e-6),
}
for k,f in B.items():
    e=evaluate(lambda F,f=f: ewm(rank(f(F)),24))
    print(f'{k:10s}', fmt(e), flush=True)
