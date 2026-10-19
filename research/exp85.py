import sys; sys.path.insert(0,'research'); exec(open('research/exp84.py').read().split('c={}')[0])
def m(B,k): return R(-s36(B['f1'],k))
c={}
for nm,f in {'m75':lambda B:m(B,75),'m90':lambda B:m(B,90),'m120':lambda B:m(B,120),'m150':lambda B:m(B,150),
             'm90+0.5h90':lambda B:m(B,90)+0.5*h(B,90),'m90+h90':lambda B:m(B,90)+h(B,90),'m120+0.5h120':lambda B:m(B,120)+0.5*h(B,120),
             'm90+m120':lambda B:m(B,90)+m(B,120),'m90+0.5m60':lambda B:m(B,90)+0.5*m(B,60)}.items():
    for sp in (1000,1500):
        c[f'{nm}@{sp}']=(lambda f,sp: lambda B: ewm(f(B),sp))(f,sp)
rows=[]
for n,fn in c.items():
    gf,vs=h12.traj(fn); amin,near,a5=angles(gf); ed=edge(fn); b=blk(gf)
    rows.append(dict(name=n,crowd=round(amin,1),near=near,v5=round(a5,1),blkmin=min(b.values()),val=round(vs,4),
                     **{f'e{p}':round(ed[p],4) for p in EDGE_FILES},emean=round(np.mean([ed[p] for p in EDGE_FILES[:3]]),4),
                     gmean=round(np.mean([ed['g'+p] for p in EDGE_FILES[:3]]),4)))
D=pd.DataFrame(rows); D.to_csv('runs/exp85.csv',index=False)
pd.set_option('display.width',260); print(D.sort_values('emean',ascending=False).to_string(index=False))
