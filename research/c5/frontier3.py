import sys, json, subprocess, os
path=sys.argv[3] if len(sys.argv)>3 else 'submissions/balanced_v6.py'; N=sys.argv[1]
def fx(d,r,m): return {"objective":"reg:squarederror","max_depth":d,"eta":0.05,"subsample":0.8,"colsample_bytree":0.8,"min_child_weight":m,"reg_lambda":5.0,"verbosity":0,"nthread":2,"seed":7}
grid=json.loads(sys.argv[2])
for g in grid:
    if 'fd' in g: g["xgb_fast"]=fx(g.pop('fd'),0,g.pop('fm')); 
    env=dict(os.environ,PARAMS=json.dumps(g))
    out=subprocess.run(['timeout','5000','python3','research/gate2.py',path,'perm',N,'031'],capture_output=True,text=True,env=env).stdout
    for l in out.splitlines():
        if '{"net"' in l:
            d=json.loads(l[l.index('{"net"'):]); z=(d['net'][0]-d['net'][1])/d['net'][2]
            print(g,'gate z %.1f real %.4f null %.4f sd %.4f'%(z,d['net'][0],d['net'][1],d['net'][2]),flush=True)
    o=subprocess.run(['timeout','3000','python3','research/c5/fw.py',path,json.dumps(g),'031,016'],capture_output=True,text=True).stdout
    print('   OOS', [x[-40:] for x in o.splitlines() if 'balanced' in x],flush=True)
