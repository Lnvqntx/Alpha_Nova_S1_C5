import sys, json, subprocess, os
path=sys.argv[1]; N=sys.argv[2]
grid=[dict(lam_fast=0.4),dict(lam_fast=0.8),dict(lam_fast=0.8,span=12),dict(lam_fast=1.2,span=12)]
for g in grid:
    env=dict(os.environ,PARAMS=json.dumps(g))
    out=subprocess.run(['timeout','3000','python3','research/gate2.py',path,'perm',N,'031'],capture_output=True,text=True,env=env).stdout
    for l in out.splitlines():
        if '{"net"' in l:
            d=json.loads(l[l.index('{"net"'):]); print(g,'perm z',{k:round((v[0]-v[1])/max(v[2],1e-9),1) for k,v in d.items() if k in ('net','ic','gross')},'real net %.4f null %.4f sd %.4f'%(d['net'][0],d['net'][1],d['net'][2]),flush=True)
