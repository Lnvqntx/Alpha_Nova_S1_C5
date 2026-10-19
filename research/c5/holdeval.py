import sys,pickle,numpy as np; sys.path.insert(0,'research/c5')
from mixopt import Mix
class H(Mix):
    def __init__(s,tag):
        S=pickle.load(open(f'cache/store_{tag}.pkl','rb')); s.E=S['edge']; s.comps=list(S['val'].keys()); s.files=sorted({int(k[1:]) for k in s.E if k[0]=='X' and k[1:].isdigit()}); s.span=24
        s.emed={p:np.median(1/s.E[f'disp{p}']) for p in s.files}
def wvec(h,w): return np.array([w.get(c,0) for c in h.comps])
if __name__=='__main__':
    sets=[pickle.load(open(f,'rb')) for f in sys.argv[1:]]
    avg={c:np.mean([w.get(c,0) for w in sets]) for c in set().union(*sets)}
    for tag in ['hold','set3']:
        h=H(tag)
        for i,w in enumerate(sets+[avg]):
            e=h.edge(wvec(h,w)); print(tag, 'avg' if i==len(sets) else sys.argv[1+i].split('/')[-1], np.round(e,4), 'mean',e.mean().round(4),'min',e.min().round(4),flush=True)
        del h
    pickle.dump(avg,open('runs/mix_avg.pkl','wb'))
