import sys; sys.path.insert(0,'research'); exec(open('research/exp76.py').read().split("c={'U'")[0])
c={}
for a in (1.0,1.5,2.0,3.0):
    for b in (0.0,0.5):
        for sp in (600,1000):
            c[f'U+{a}lt+{b}v7@{sp}']=(lambda a,b,sp: lambda B: ewm(U(B)+a*ltcore(B)/2+b*v7core(B),sp))(a,b,sp)
D=screen(c,show=False); D.to_csv('runs/exp77.csv',index=False)
pd.set_option('display.width',250); print(D.sort_values('emean',ascending=False).to_string(index=False))
