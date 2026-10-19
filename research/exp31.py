import sys; sys.path.insert(0,'research')
from ev2 import *
def raw(w):
    return [sum(c*z[k].astype(np.float64) for k,c in w.items()) for z in L]
def orth_rows(S, Bs, frac=1.0):
    """per-row OLS residual of S on basis list Bs (each T,N), removing frac of the fit"""
    out=[]
    for i in range(len(S)):
        s=S[i]-S[i].mean(1,keepdims=True); B=np.stack([b[i]-b[i].mean(1,keepdims=True) for b in Bs],-1)
        BtB=np.einsum('tnk,tnl->tkl',B,B)+1e-9*np.eye(B.shape[-1]); Bts=np.einsum('tnk,tn->tk',B,s)
        beta=np.linalg.solve(BtB,Bts[...,None])[...,0]; out.append(s-frac*np.einsum('tnk,tk->tn',B,beta))
    return out
def smooth(R,span=96): 
    o=[]
    for r in R: S=ewm_np(r,span)[BURN:]; o.append(S-S.mean(1,keepdims=True))
    return o
if True:
  pass
v2=sig(V2()); plain=sig({'m2_k0':1,'m3_k0':1})
P=[raw({'m1_k0':1}),raw({'m2_k0':1}),raw({'m3_k0':1})]
v2r=raw(V2())
if __name__=='__main__':
 for frac in [0.5,0.75,1.0]:
    for span in [96,144]:
        S=smooth(orth_rows(v2r,P,frac),span)
        print('v2 orth plain frac',frac,'span',span,'sh',round(sharpe(S),4),'c_v2',round(corr(S,v2),3),'c_plain',round(corr(S,plain),3),'odd',round(sharpe(S,range(0,31,2)),4),'even',round(sharpe(S,range(1,31,2)),4),flush=True)
