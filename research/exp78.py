import sys; sys.path.insert(0,'research'); exec(open('research/exp76.py').read().split("c={'U'")[0])
import h12
refs={n:np.load(f'cache/gf_{n}.npy') for n in ['v2','v3','v7','v8','v9','v11','demo']}
c={'A=U+1.5lt+0.5v7@600':lambda B: ewm(U(B)+0.75*ltcore(B)+0.5*v7core(B),600),
   'B=U+2lt+0.5v7@1000':lambda B: ewm(U(B)+1.0*ltcore(B)+0.5*v7core(B),1000),
   'C=U+1.5lt@600':lambda B: ewm(U(B)+0.75*ltcore(B),600),
   'D=U+1.5lt+0.25v7@600':lambda B: ewm(U(B)+0.75*ltcore(B)+0.25*v7core(B),600)}
for n,fn in c.items():
    gf,_=h12.traj(fn)
    print(n, {k:round(float(np.degrees(np.arccos(np.clip((gf*v).sum(1).mean(),-1,1)))),1) for k,v in refs.items()})
