import sys, numpy as np
sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
from clus import CL, cl
from lib import rk, ewm, dm
from gen import gen, pc1abs
CL['T2']=(['acsign_720','acsignlo_720','acsignhi_720','acsign_336','cov36_336','acsign_hilo_720','acsign2_720'],1)
CL['X2']=(['xlead_720','xfollow_336','xfollowS_720','xlead72_720','xleadS_720','xfollowlo_336'],1)
G=gen()
COMP={'T2':cl('T2'),'X2':cl('X2'),'B':cl('B'),'M':cl('M'),'K':cl('K'),
      'lev':lambda L: G['lev_720'](L),'fundvol':lambda L: G['fundvol_720'](L),'npark':lambda L: -G['park_cc_720'](L),
      'jump':lambda L: G['jump_720'](L),'volratio':lambda L: G['volratio_720'](L),'negfund':lambda L: -L['fund_1'],
      'lo336':lambda L: L['lo_336'],'mom3':lambda L: L['mom_3'],'flowshare':lambda L: G['flowshare_720'](L),
      'hi1000':lambda L: L['hi_1000'],'vol168':lambda L: L['vol_168'],'skew36':lambda L: L['skew36_720'],'corrmkt168':lambda L: L['corrmkt_168'],
      'momv30':lambda L: L['mom_30'],'upbeta':lambda L: L['upbeta_168'],'betaasym':lambda L: L['betaasym_336'],'maxret':lambda L: L['maxret_720'],
      'rngmkt':lambda L: G['rng_mktcorr_168'](L),'pcbeta1':lambda L: G['pcbeta1_168'](L),'fundac':lambda L: G['fund_ac_720'](L),
      'flowvol':lambda L: G['flowvol_720'](L),'f5slow':lambda L: L['f5_720'],'hilocorr':lambda L: G['hi_lo_corr_720'](L)}
COMP['pcbeta1']=lambda L: pc1abs(L)
def mixfn(w):
    return lambda L: sum(wi*rk(COMP[k](L)) for k,wi in w.items() if wi>0.003)
G2=gen()
COMP.update({
 'lev168':lambda L: G2['lev_168'](L), 'npark168':lambda L: -G2['park_cc_168'](L), 'fundvol168':lambda L: G2['fundvol_168'](L),
 'fundac168':lambda L: G2['fund_ac_168'](L), 'flowvol168':lambda L: G2['flowvol_168'](L), 'flowshare168':lambda L: G2['flowshare_168'](L),
 'jump168':lambda L: G2['jump_168'](L), 'volratio168':lambda L: G2['volratio_168'](L), 'rngmkt720':lambda L: G2['rng_mktcorr_720'](L),
 'hilocorr168':lambda L: G2['hi_lo_corr_168'](L), 'pc1_720':lambda L: pc1abs(L,720,720), 'fundsign720':lambda L: -G2['fundsign_720'](L),
})
