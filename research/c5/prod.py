import sys, itertools, numpy as np; sys.path.insert(0,'research/c5')
from comps import COMP
from lib import rk, ewm
BASE={'vol':lambda L: L['vol_720'],'beta':lambda L: L['beta36_168'],'mom14':lambda L: L['mom_14'],'mom30':lambda L: L['mom_30'],
      'fund':lambda L: L['fund_336'],'kurt':lambda L: L['kurt_2000'],'f5':lambda L: L['f5_720'],'lo':lambda L: L['lo_336'],
      'upbeta':COMP['upbeta'],'T2':COMP['T2'],'X2':COMP['X2'],'fundvol':COMP['fundvol'],'lev':COMP['lev'],'npark':COMP['npark']}
def products():
    P={}
    for a,b in itertools.combinations(BASE,2):
        P[f'{a}*{b}']=(lambda a,b: lambda L: rk(BASE[a](L))*rk(BASE[b](L)))(a,b)
    return P
