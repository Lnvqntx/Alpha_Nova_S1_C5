import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import fixed, stats, wf_ridge
tests={
 '-F6':{'F6':-1}, '-F6e':{'F6e':-1}, '-F6 -F6e':{'F6':-.5,'F6e':-.5},
 '-F6 +vol':{'F6':-1,'vol':.5}, '-F6 +vol +beta':{'F6':-1,'vol':.5,'beta':.5},
 '-F6 +vol +beta +h6m2':{'F6':-1,'vol':.5,'beta':.5,'h6_m2':.5},
 '-F6 +vol +beta -F1m3':{'F6':-1,'vol':.5,'beta':.5,'F1m3':-.5},
 '-F6e +vol720 +beta':{'F6e':-1,'vol720':.5,'beta':.5},
}
for sp in [168,336]:
    for k,w in tests.items(): print(sp, f'{k:24s}', *stats(fixed(w,sp)), flush=True)
