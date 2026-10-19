"""fullwf with params on several files: python fw.py path '{"lam":0}' 031,016"""
import sys, json, time; sys.path.insert(0,'.'); sys.path.insert(0,'research')
import warnings; warnings.filterwarnings('ignore')
import fullwf
path=sys.argv[1]; params=json.loads(sys.argv[2]); files=sys.argv[3].split(',')
res=[]
for f in files:
    n=len(fullwf.data(f)['features']); st=max(4000,n-33332)
    r=fullwf.run(path, params, per=f, start=st); res.append(r['sharpe']); fullwf._D.clear()
print(path.split('/')[-1], params, dict(zip(files,res)), 'mean', round(sum(res)/len(res),4), flush=True)
