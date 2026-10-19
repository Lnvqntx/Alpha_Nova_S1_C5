import sys; sys.path.insert(0,'research')
from exp33 import *
cands={
 'k8 trio':{'m1_k8':.5,'m2_k8':1,'m3_k8':1,'F6e':.5},
 'k8+k10':{'m2_k8':1,'m3_k8':1,'m2_k10':.5,'m3_k10':.5,'F6e':.5},
 'k6k8':{'m2_k6':.5,'m3_k6':.5,'m2_k8':.5,'m3_k8':.5,'m1v_k8':.5,'F6e':.5},
 'k8 m1v':{'m2_k8':1,'m3_k8':1,'m1v_k8':.5,'F6e':.5},
 'k8 +m7':{'m2_k8':1,'m3_k8':1,'m7_k8':.5,'m1v_k8':.5,'F6e':.5},
}
for nm,w in cands.items():
    r=raw(w)
    for frac in [0.0,0.3,0.5]:
        S=smooth(orth_rows(r,P2,frac)) if frac>0 else smooth(r)
        print(f'{nm:8s} frac {frac} sh {sharpe(S):.4f} odd {sharpe(S,range(0,31,2)):.4f} even {sharpe(S,range(1,31,2)):.4f} maxc {maxc(S)} c_v2 {corr(S,v2):.3f}',flush=True)
