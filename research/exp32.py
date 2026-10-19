import sys; sys.path.insert(0,'research')
from exp31 import *
plainS=plain
for k in ['m1_k10','m2_k10','m3_k10','m2_k12','m7_k6','m7_k8','m14_k6','m14_k8','m2_k2','m1v_k2','nF5','m2_ch','m3_ch','m1_k0','m2_k0']:
    S=smooth(orth_rows(raw({k:1}),[v2r]))
    print(f'{k:8s} orth v2: sh {sharpe(S):+.4f} c_v2 {corr(S,v2):+.3f} c_plain {corr(S,plainS):+.3f}',flush=True)
