import sys, json, subprocess, os
path='submissions/balanced_v4f.py'
grid=[{"lam":1.0,"lam_fast":0.6},{"lam":1.5,"lam_fast":0.6},{"lam":1.5,"lam_fast":0.9},{"lam":0.5,"lam_fast":0.9}]
for g in grid:
    env=dict(os.environ,PARAMS=json.dumps(g))
    out=subprocess.run(['timeout','3000','python3','research/gate2.py',path,'perm','24','031'],capture_output=True,text=True,env=env).stdout
    for l in out.splitlines():
        if '{"net"' in l:
            d=json.loads(l[l.index('{"net"'):]); z=(d['net'][0]-d['net'][1])/d['net'][2]
            print(g,'gate z %.1f real %.4f null %.4f sd %.4f'%(z,d['net'][0],d['net'][1],d['net'][2]),flush=True)
    o=subprocess.run(['timeout','3000','python3','research/c5/fw.py',path,json.dumps(g),'031,016'],capture_output=True,text=True).stdout
    print('   OOS', [x for x in o.splitlines() if 'balanced' in x],flush=True)
