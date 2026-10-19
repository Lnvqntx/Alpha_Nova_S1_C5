import sys, numpy as np, pandas as pd; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
from lib import library, rk, dm, ewm
from acfam2 import acfam2
from scr import edge, csc
def ex(F): return acfam2(F)
SRC={'acsign':lambda L: rk(L['acsign_720']),'cov36':lambda L: rk(L['cov36_336']),'beta36':lambda L: rk(L['acmm_168']),
     'mom14':lambda L: rk(L['mom14']),'negkurt':lambda L:-rk(L['kurt2000']),'lo336':lambda L: rk(L['lo@336']),
     'xlead':lambda L: rk(L['xlead_720']),'xfollow':lambda L: rk(L['xfollow_336']),'negfund':lambda L:-rk(L['fund@1'])}
if __name__=='__main__':
    import scr; L,X,T=scr.data(31,ex); n=len(T); st=n-33332
    S={k:f(L)[st:] for k,f in SRC.items()}
    M=pd.DataFrame({a:{b:round(np.nanmean(csc(S[a],S[b])),2) for b in S} for a in S}); print(M.to_string())
