import sys, json, subprocess, os
path=sys.argv[1]; N=sys.argv[2]
def X(d,r,mc): return {"objective":"reg:squarederror","max_depth":d,"eta":0.05,"subsample":0.8,"colsample_bytree":0.8,"min_child_weight":mc,"reg_lambda":5.0,"verbosity":0,"nthread":2,"seed":7}
grid=[dict(lam=0.5,n_rounds=200,xgb_params=X(5,200,100),fast_scale=False),
      dict(lam=0.8,n_rounds=200,xgb_params=X(5,200,100),fast_scale=False),
      dict(lam=0.5,n_rounds=300,xgb_params=X(6,300,50),fast_scale=False),
      dict(lam=0.5,n_rounds=200,xgb_params=X(5,200,100),fast_scale=False,detilt_span=1)]
for g in grid:
    env=dict(os.environ,PARAMS=json.dumps(g))
    out=subprocess.run(['timeout','2500','python3','research/gate2.py',path,'perm',N,'031'],capture_output=True,text=True,env=env).stdout
    for l in out.splitlines():
        if '{"net"' in l:
            d=json.loads(l[l.index('{"net"'):]); print({k:(v if k!='xgb_params' else (v['max_depth'],v['min_child_weight'])) for k,v in g.items()}, 'perm z',{k:round((v[0]-v[1])/max(v[2],1e-9),1) for k,v in d.items() if k in ('net','ic','gross')},'real net %.4f null %.4f sd %.4f'%(d['net'][0],d['net'][1],d['net'][2]),flush=True)
