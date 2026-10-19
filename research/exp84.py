"""lt-free long-horizon blends; report crowd, v5 AND distance to every blocked upload (v2,v7,v9,v11,v12)."""
import sys; sys.path.insert(0,'research'); exec(open('research/exp81.py').read().split('grid=[]')[0])
import h12
BL={n:np.load(f'cache/gf_{n}.npy') for n in ['v2','v7','v9','v11','v12']}
def blk(gf): return {n:round(float(np.degrees(np.arccos(np.clip((gf*X).sum(1).mean(),-1,1)))),1) for n,X in BL.items()}
def h(B,m): return R(-hedge(s36(B['f1'],m),B['V'],B['ok'],6))
c={}
for nm,f in {'hlt':lambda B:P(B)['hlt'],'m60':lambda B:P(B)['m60'],'h60':lambda B:P(B)['h60'],
             'hlt+m60':lambda B:0.5*P(B)['hlt']+P(B)['m60'],'hlt+h60':lambda B:P(B)['hlt']+P(B)['h60'],
             'm60+h60':lambda B:P(B)['m60']+P(B)['h60'],'hlt+m60+h60':lambda B:0.5*P(B)['hlt']+P(B)['m60']+0.5*P(B)['h60'],
             'h45':lambda B:h(B,45),'h90':lambda B:h(B,90),'m90':lambda B:R(-s36(B['f1'],90)),
             'h45+h90':lambda B:h(B,45)+h(B,90),'m60+m90':lambda B:P(B)['m60']+R(-s36(B['f1'],90)),
             'hlt+h90':lambda B:P(B)['hlt']+h(B,90)}.items():
    for sp in (600,1000):
        c[f'{nm}@{sp}']=(lambda f,sp: lambda B: ewm(f(B),sp))(f,sp)
rows=[]
for n,fn in c.items():
    gf,vs=h12.traj(fn); amin,near,a5=angles(gf); ed=edge(fn); b=blk(gf)
    rows.append(dict(name=n,crowd=round(amin,1),near=near,v5=round(a5,1),blkmin=min(b.values()),**b,val=round(vs,4),
                     **{f'e{p}':round(ed[p],4) for p in EDGE_FILES},emean=round(np.mean([ed[p] for p in EDGE_FILES[:3]]),4)))
    print(rows[-1],flush=True)
D=pd.DataFrame(rows); D.to_csv('runs/exp84.csv',index=False)
pd.set_option('display.width',260); print(D.sort_values('emean',ascending=False).to_string(index=False))
