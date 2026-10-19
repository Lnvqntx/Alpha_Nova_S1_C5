import sys; sys.path.insert(0,'research')
from exp31 import *
fam={}
for k in ['m1_k0','m2_k0','m3_k0','m7_k0','m1v_k0','nF5']:
    for sp in [24,72,168]:
        fam[(k,sp)]=sig({k:1},sp)
fam[('plain23',96)]=plain
def maxc(S):
    cs={kk:corr(S,v) for kk,v in fam.items()}; kk=max(cs,key=lambda x:abs(cs[x])); return kk,round(cs[kk],3)
if __name__=='__main__':
  print('v2', maxc(v2))
  for frac in [0.5,0.6,0.7,0.8]:
    S=smooth(orth_rows(v2r,P,frac))
    print('frac',frac,'sh',round(sharpe(S),4),'maxc plain-family',maxc(S),'c_v2',round(corr(S,v2),3),flush=True)
P2=P+[raw({'m7_k0':1}),raw({'m1v_k0':1})]
if __name__=='__main__':
  for frac in [0.6,0.8]:
    S=smooth(orth_rows(v2r,P2,frac))
    print('P2 frac',frac,'sh',round(sharpe(S),4),'maxc',maxc(S),'c_v2',round(corr(S,v2),3),flush=True)
