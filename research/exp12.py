import sys; sys.path.insert(0,'research')
from exp10 import run
for L in [4000,8760,15000,25000]:
  for sel in [[0],[0,2],[0,2,5]]:
    sh,W=run(sel,L=L); print(L,sel, sh, 'w',W.mean(0).round(4),'frac>0',(W>0).mean(0).round(2), flush=True)
