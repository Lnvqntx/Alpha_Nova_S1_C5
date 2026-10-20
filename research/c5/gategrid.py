import sys, json, subprocess, os
path=sys.argv[1]; N=sys.argv[2]
X='{"objective":"reg:squarederror","max_depth":3,"eta":0.05,"subsample":0.8,"colsample_bytree":0.8,"min_child_weight":300,"reg_lambda":5.0,"verbosity":0,"nthread":2,"seed":7}'
grid=[{"lam":0.6,"n_rounds":60,"ov_span":48},{"lam":1.0,"n_rounds":100,"ov_span":48},{"lam":1.0,"n_rounds":150,"ov_span":96},
      {"lam":1.5,"n_rounds":150,"ov_span":96},{"lam":1.0,"n_rounds":100,"ov_span":1}]
for g in grid:
    g=dict(g); g['xgb_params']=json.loads(X)
    env=dict(os.environ,PARAMS=json.dumps(g))
    out=subprocess.run(['timeout','1500','python3','research/gate2.py',path,'perm',N,'031'],capture_output=True,text=True,env=env).stdout
    for l in out.splitlines():
        if '{"net"' in l:
            d=json.loads(l[l.index('{"net"'):]); print({k:v for k,v in g.items() if k!='xgb_params'}, 'perm z',{k:round((v[0]-v[1])/max(v[2],1e-9),1) for k,v in d.items() if k in ('net','ic','gross')},'real net %.4f null %.4f'%(d['net'][0],d['net'][1]),flush=True)
