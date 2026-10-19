import sys; sys.path.insert(0,'research'); from h12 import *
R=rk
def tsz(x,s=720):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
def crowd_basis(B):
    d1=B['d1']; vol=B['vol']
    raw=[(B['f1']/vol,336),(B['f4'],600),(B['f6'],600),(B['f5s'],336),(vol,168),(np.abs(B['f5s']),336),((B['f3']-B['f4'])/vol,336),(B['f1']-B['f3'],336),(B['f1'],168)]
    return [dm(ewm(R(x),s)) for x,s in raw]
def resid(S,B,frac=1.0,idx=None):
    X=crowd_basis(B); X=np.stack(X if idx is None else [X[i] for i in idx],-1)
    G=np.einsum('tnk,tnj->tkj',X,X)+1e-6*np.eye(X.shape[-1])[None]; b=np.einsum('tnk,tn->tk',X,dm(S))
    return dm(S)-frac*np.einsum('tnk,tk->tn',X,np.linalg.solve(G,b[...,None])[...,0])
zf6=lambda B: R(tsz(-B['f6'],2000)); zb=lambda B: R(tsz(ewm(dm(B['d1'])*B['d1'].mean(1,keepdims=True),720),168))
zv=lambda B: R(-tsz(B['vol'],168)); zm14=lambda B: R(tsz(s36(B['f1'],14),2000)); zm30=lambda B: R(-tsz(s36(B['f1'],30),168))
c={}
c['U3=zf6+zb+zv']=lambda B: ewm(zf6(B)+zb(B)+zv(B),336)
c['U2=zf6+zb']=lambda B: ewm(zf6(B)+zb(B),336)
c['M=zm14+zm30']=lambda B: ewm(zm14(B)+zm30(B),336)
c['rM']=lambda B: resid(ewm(zm14(B)+zm30(B),336),B)
c['rM.7']=lambda B: resid(ewm(zm14(B)+zm30(B),336),B,0.7)
c['U3+M']=lambda B: ewm(zf6(B)+zb(B)+zv(B)+zm14(B)+zm30(B),336)
c['r(U3+M)']=lambda B: resid(ewm(zf6(B)+zb(B)+zv(B)+zm14(B)+zm30(B),336),B)
c['r(U3+M).7']=lambda B: resid(ewm(zf6(B)+zb(B)+zv(B)+zm14(B)+zm30(B),336),B,0.7)
c['U3+rM']=lambda B: ewm(zf6(B)+zb(B)+zv(B),336)/3*1.5+resid(ewm(zm14(B)+zm30(B),336),B)
c['r(U3+M)@600']=lambda B: resid(ewm(zf6(B)+zb(B)+zv(B)+zm14(B)+zm30(B),600),B)
D=screen(c); D.to_csv('runs/exp73.csv',index=False)
