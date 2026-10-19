import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import stats
from harness import load
from blend import make
F,_,_,_=load(31)
for wh,wr in [(1,0.75),(1,1.0),(1,1.25),(0.75,1.0),(1.5,1.0)]:
    for span in [240,336,480]:
        S=make(ff.Z,F,wh,wr,span); a=stats(S); print(f'wh{wh} wr{wr} span{span}', a[0], a[2], flush=True)
