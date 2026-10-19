import sys,pickle,numpy as np,gc; sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
import scr, nov; from lib import rk; from gen import pc1abs
for tag in sys.argv[1:]:
    S=pickle.load(open(f'cache/store_{tag}.pkl','rb')); E=S['edge']
    files=sorted({int(k[1:]) for k in E if k[0]=='X' and k[1:].isdigit()})
    for p in files:
        L,X,T=scr.data(p,None); n=len(T); st=max(4000,n-33332); E[f'pcbeta1@{p}']=rk(pc1abs(L))[st:].astype(np.float32); scr._D.clear(); gc.collect()
    if S['nv']:
        S['val']['pcbeta1']=[rk(pc1abs(w['L'])).astype(np.float32) for w in nov.val()]
    pickle.dump(S,open(f'cache/store_{tag}.pkl','wb'),protocol=4); print('patched',tag,flush=True); del S; gc.collect()
