"""Exact site-style novelty of a cached trajectory cache/gf_{name}.npy vs crowd (simple signals) and our submissions."""
import sys, pickle, numpy as np
n=sys.argv[1]; g=np.load(f'cache/gf_{n}.npy')
T=pickle.load(open('cache/simple_sig_traj.pkl','rb'))
a={f'{k}@{s}':np.degrees(np.arccos(min(1,abs((g*X).sum(1).mean())))) for (k,s),X in T.items()}
top=sorted(a.items(),key=lambda x:x[1])[:5]
print('crowd nearest:',[(k,round(v,1)) for k,v in top])
for r in ['v5','v2','v3','v7','v8','v9','v11','demo']:
    h=np.load(f'cache/gf_{r}.npy'); print(r, round(float(np.degrees(np.arccos(np.clip((g*h).sum(1).mean(),-1,1)))),1), end=' | ')
print()
