import sys, pickle, numpy as np; sys.path.insert(0,'.'); sys.path.insert(0,'research'); sys.path.insert(0,'research/c5')
from scipy.signal import lfilter
from city_tools import compute_gauge_fixed
import crowd5, nov
def ewmf(a,span):
    w=1-2/(span+1); num=lfilter([1.0],[1.0,-w],a,axis=0); den=lfilter([1.0],[1.0,-w],np.ones((a.shape[0],1)),axis=0); return num/den
class Mix:
    def __init__(self, tag='sel', span=24):
        S=pickle.load(open(f'cache/store_{tag}.pkl','rb')); self.E=S['edge']; self.V=S['val']; self.vd=S['vdisp']; self.nv=S['nv']; self.gm=S['gm']
        self.comps=list(self.V.keys()); self.files=sorted({int(k[1:]) for k in self.E if k[0]=='X' and k[1:].isdigit()}); self.span=span
        self.refs={k:v for k,v in nov.refs().items()}; self.crowd=crowd5.load()
        allr={**{('R:'+k):v for k,v in self.refs.items()},**{('C:'+k):v for k,v in self.crowd.items()}}
        self.rn=list(allr); self.RM=np.stack([allr[k] for k in self.rn],0).astype(np.float32)   # (M,24800,19)
        md=np.concatenate(self.vd); self.vmed=np.median(1/md)
        self.emed={p:np.median(1/self.E[f'disp{p}']) for p in self.files}
    def _sc(self,disp,med): return np.clip((1/disp)/med,1/3,3)
    def edge(self,w):
        out=[]
        for p in self.files:
            S=sum(wi*self.E[f'{k}@{p}'] for k,wi in zip(self.comps,w) if wi!=0)
            S=ewmf(S*self._sc(self.E[f'disp{p}'],self.emed[p]),self.span); S=S-S.mean(1,keepdims=True)
            X=self.E[f'X{p}']; Pl=np.vstack([np.zeros((1,20)),S[:-1]]); Pl2=np.vstack([np.zeros((1,20)),Pl[:-1]])
            r=(Pl*X).sum(1)-0.0005*np.abs(Pl-Pl2).sum(1); r[0]=0; out.append(r.mean()/r.std())
        return np.array(out)
    def traj(self,w):
        G=[]
        for i in range(len(self.nv)):
            S=sum(wi*self.V[k][i] for k,wi in zip(self.comps,w) if wi!=0)
            S=ewmf(S*self._sc(self.vd[i],self.vmed),self.span)[-self.nv[i]:]; S=S-S.mean(1,keepdims=True)
            G.append(compute_gauge_fixed(S[:len(self.gm[i])],self.gm[i][:len(S)]))
        return np.concatenate(G).astype(np.float32)
    def angles(self,gf):
        c=np.einsum('mtd,td->m',self.RM,gf)/gf.shape[0]
        a=np.degrees(np.arccos(np.clip(np.abs(c),0,1)))
        return dict(zip(self.rn,a))
    def evaluate(self,w):
        e=self.edge(w); a=self.angles(self.traj(w)); k=min(a,key=a.get)
        return e, a[k], k, a
if __name__=='__main__':
    M=Mix(); print(M.comps)
    rng=np.random.default_rng(0); best=[]
    thr=float(sys.argv[1]) if len(sys.argv)>1 else 68
    for it in range(int(sys.argv[2]) if len(sys.argv)>2 else 200):
        w=rng.dirichlet(np.ones(len(M.comps))*0.5)*(rng.random(len(M.comps))<0.7)
        if w.sum()==0: continue
        e,amin,k,_=M.evaluate(w); score=e.mean() if amin>=thr else -1+amin/100
        best.append((score,e.mean(),e.min(),amin,k,np.round(w/w.sum(),3)))
        if it%20==0: print(it, sorted(best,key=lambda x:-x[0])[0][:5], flush=True)
    best=sorted(best,key=lambda x:-x[0])
    for b in best[:10]: print(round(b[1],4),round(b[2],4),round(b[3],1),b[4],dict(zip(M.comps,b[5])))
    pickle.dump(best,open('runs/mixopt_rand.pkl','wb'))
