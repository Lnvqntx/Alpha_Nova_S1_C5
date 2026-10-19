"""Remove the binding crowd direction (own-history z of F4, and F4 level) from top blends, post-smoothing."""
import sys; sys.path.insert(0,'research'); exec(open('research/exp81.py').read().split('grid=[]')[0])
def basis(B):
    return [dm(ewm(R(tsz(B['f4'],2000)),600)), dm(ewm(R(tsz(B['f4'],720)),600)), dm(ewm(R(B['f4']),600))]
def resid(S,B,frac,nb):
    X=np.stack(basis(B)[:nb],-1); G=np.einsum('tnk,tnj->tkj',X,X)+1e-6*np.eye(nb)[None]; b=np.einsum('tnk,tn->tk',X,dm(S))
    return dm(S)-frac*np.einsum('tnk,tk->tn',X,np.linalg.solve(G,b[...,None])[...,0])
W={'A':(0.5,0,0,0,0.5,1000),'B':(1,1,0,0,0,600),'C':(0,0.5,1,0.25,0,600),'D':(0,0.5,1,0,0,600),'E':(0.5,0.5,0.5,0.25,0.5,1000)}
c={}
for nm,w in W.items():
    f=(lambda w: lambda B: ewm(sum(wi*P(B)[n] for wi,n in zip(w[:5],['lt','hlt','m60','zb','h60'])),w[5]))(w)
    c[nm]=f
    for frac in (0.5,1.0):
        for nb in (1,3):
            c[f'{nm} r{frac}x{nb}']=(lambda f,frac,nb: lambda B: resid(f(B),B,frac,nb))(f,frac,nb)
D=screen(c,show=False); D.to_csv('runs/exp82.csv',index=False)
pd.set_option('display.width',250); print(D.to_string(index=False))
