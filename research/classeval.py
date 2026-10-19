import sys, importlib.util, numpy as np, pandas as pd, time
sys.path.insert(0,'.'); sys.path.insert(0,'research')
from data_loader import load_period
from evaluation import backtest
def load_cls(path):
    spec=importlib.util.spec_from_file_location('sub',path); m=importlib.util.module_from_spec(spec); sys.modules['sub']=m; spec.loader.exec_module(m)
    from predictor import Predictor
    return [v for v in vars(m).values() if isinstance(v,type) and issubclass(v,Predictor) and v is not Predictor][0]
def run(path, hist=0, periods=range(1,32), params=None, verbose=False, gen=True):
    C=load_cls(path); R=[]
    for p in periods:
        d=load_period(f'{p:03d}'); n=len(d['features']); v=min(800,int(.2*n)); ntr=n-v
        m=C()
        if params: 
            for k,val in params.items(): setattr(m,k,val)
        if gen and hasattr(m,'generate_features'): m.generate_features(d['features'])
        m.train(d['features'].iloc[:ntr], d['target'].iloc[:ntr])
        P=m.predict(d['features'].iloc[ntr-hist:])
        P=P.iloc[hist:]
        r=backtest(P, d['returns'].iloc[ntr:]); R.append(r)
        if verbose: print(p, round(r.mean()/r.std(),4), flush=True)
    r=pd.concat(R,ignore_index=True); return r.mean()/r.std()
if __name__=='__main__':
    path=sys.argv[1]
    print('with generate_features', round(run(path,0),4), flush=True)
    print('without', round(run(path,0,gen=False),4), flush=True)
