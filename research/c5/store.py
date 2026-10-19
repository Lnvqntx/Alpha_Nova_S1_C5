"""Store raw component signals (ranked, unsmoothed) on edge files (last 33k rows) and val windows."""
import sys, numpy as np, gc; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
import scr, nov; from clus import CL, cl; from lib import rk, ewm, dm
from gen import gen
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
FILES=[int(x) for x in sys.argv[1].split(',')]; tag=sys.argv[2]
out={}
for p in FILES:
    L,X,T=scr.data(p,None); n=len(T); st=max(4000,n-33332)
    d=L.B['d1']; disp=np.sqrt(ewm((dm(d)**2).mean(1,keepdims=True),168))+1e-9
    out[f'X{p}']=X[st:].astype(np.float32); out[f'T{p}']=T[st:].astype(np.float32); out[f'disp{p}']=disp[st:].astype(np.float32)
    for k,f in COMP.items(): out[f'{k}@{p}']=rk(f(L))[st:].astype(np.float32)
    scr._D.clear(); gc.collect(); print('file',p,flush=True)
V={k:[] for k in COMP}; D=[]; XV=[]
for w in (nov.val() if 'noval' not in sys.argv else []):
    L=w['L']; nv=w['nv']; d=L.B['d1']; disp=np.sqrt(ewm((dm(d)**2).mean(1,keepdims=True),168))+1e-9
    for k,f in COMP.items(): V[k].append(rk(f(L)).astype(np.float32))
    D.append(disp.astype(np.float32))
for k in COMP: out[f'val_{k}']=np.concatenate([x for x in V[k]],0) if False else None
# keep per-window full (with warm-up) to allow smoothing before cutting
import pickle
pickle.dump({'edge':out,'val':{k:V[k] for k in COMP},'vdisp':D,'nv':[w['nv'] for w in nov.val()] if D else [],'gm':[w['gm'] for w in nov.val()] if D else []},open(f'cache/store_{tag}.pkl','wb'),protocol=4)
print('saved')
