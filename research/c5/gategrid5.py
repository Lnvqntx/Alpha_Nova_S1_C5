import sys, json, subprocess, os
path=sys.argv[1]; N=sys.argv[2]
def X(d,mc,l2=20.0): return {"objective":"reg:squarederror","max_depth":d,"eta":0.05,"subsample":0.7,"colsample_bytree":0.7,"min_child_weight":mc,"reg_lambda":l2,"verbosity":0,"nthread":2,"seed":11}
grid=[dict(lam=1.2,n_rounds=100,xgb_params=X(1,20000,100.0)),dict(lam=1.0,n_rounds=100,xgb_params=X(1,50000,200.0)),
      dict(lam=1.5,n_rounds=150,xgb_params=X(1,50000,200.0)),dict(lam=2.0,n_rounds=150,xgb_params=X(1,50000,200.0))]
for g in grid:
    env=dict(os.environ,PARAMS=json.dumps(g))
    out=subprocess.run(['timeout','2500','python3','research/gate2.py',path,'perm',N,'031'],capture_output=True,text=True,env=env).stdout
    for l in out.splitlines():
        if '{"net"' in l:
            d=json.loads(l[l.index('{"net"'):]); print({k:(v if k!='xgb_params' else (v['max_depth'],v['min_child_weight'])) for k,v in g.items()}, 'perm z',{k:round((v[0]-v[1])/max(v[2],1e-9),1) for k,v in d.items() if k in ('net','ic','gross')},'real net %.4f null %.4f sd %.4f'%(d['net'][0],d['net'][1],d['net'][2]),flush=True)
