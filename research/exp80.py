"""Edge components under the validated combined crowd (cache/crowd_all.pkl). Rule: crowd >= 72, v5 >= 65."""
import sys; sys.path.insert(0,'research'); from h12 import *
R=rk
def tsz(x,s):
    m=ewm(x,s); return (x-m)/np.sqrt(ewm((x-m)**2,s)+1e-14)
def lt(B): return 0.5*(1.25*R(-s36(B['f1'],30))-0.75*R(-s36(B['f1'],14))-0.5*R(-hedge(s36(B['f1'],14),B['V'],B['ok'],6)))
def zb(B): return R(tsz(ewm(dm(B['d1'])*B['d1'].mean(1,keepdims=True),720),168))
def hlt(B,k=6):
    return 0.5*(1.25*R(-hedge(s36(B['f1'],30),B['V'],B['ok'],k))-0.75*R(-hedge(s36(B['f1'],14),B['V'],B['ok'],k)))
c={'lt@600':lambda B: ewm(lt(B),600),'lt@1000':lambda B: ewm(lt(B),1000),'zb@600':lambda B: ewm(zb(B),600),
   'lt+0.5zb@600':lambda B: ewm(lt(B)+0.5*zb(B),600),'lt+zb@600':lambda B: ewm(lt(B)+zb(B),600),
   'hlt6@600':lambda B: ewm(hlt(B,6),600),'hlt3@600':lambda B: ewm(hlt(B,3),600),
   'lt+hlt6@600':lambda B: ewm(lt(B)+hlt(B,6),600),
   'm30rev@600':lambda B: ewm(R(-s36(B['f1'],30)),600),'m14mom@600':lambda B: ewm(R(s36(B['f1'],14)),600),
   'm30-m14 h@600':lambda B: ewm(R(-hedge(s36(B['f1'],30)-s36(B['f1'],14),B['V'],B['ok'],6)),600),
   'm60rev@600':lambda B: ewm(R(-s36(B['f1'],60)),600),'m30rev-m7@600':lambda B: ewm(R(-s36(B['f1'],30))+0.5*R(s36(B['f1'],7)),600)}
D=screen(c,show=False); D.to_csv('runs/exp80.csv',index=False)
pd.set_option('display.width',250); print(D.to_string(index=False))
