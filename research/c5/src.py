from lib import rk
SRC={'acsign':lambda L: rk(L['acsign_720']),'cov36':lambda L: rk(L['cov36_336']),'beta36':lambda L: rk(L['beta36_168']),
     'mom14':lambda L: rk(L['mom_14']),'negkurt':lambda L:-rk(L['kurt_2000']),'lo336':lambda L: rk(L['lo_336']),
     'xlead':lambda L: rk(L['xlead_720']),'xfollow':lambda L: rk(L['xfollow_336']),'negfund':lambda L:-rk(L['fund_1'])}
def mk(keys, w=None):
    w=w or [1]*len(keys); return lambda L: sum(wi*SRC[k](L) for k,wi in zip(keys,w))
