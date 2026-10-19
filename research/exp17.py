import sys; sys.path.insert(0,'research')
from fast import *
odd=range(0,31,2); even=range(1,31,2)
cands=['rev36','rev72','rev108','rev252','rev36v','nF5e72','nF5e24','F6e','F6','vol','nvol','rev36_l12','revxF5','absF5','mom1080']
sel={'rev72':1.0}
best=score(W(**sel),periods=odd)[0]
for it in range(5):
    trial=[]
    for c in cands:
        if c in sel: continue
        for a in [-0.5,-0.25,0.25,0.5,1.0]:
            s=dict(sel); s[c]=a; trial.append((score(W(**s),periods=odd)[0],c,a))
    trial.sort(reverse=True); sc,c,a=trial[0]
    if sc<=best+0.0003: break
    sel[c]=a; best=sc
    print(it, sel, 'odd',round(sc,4),'even',round(score(W(**sel),periods=even)[0],4),'all',np.round(score(W(**sel)),4), flush=True)
