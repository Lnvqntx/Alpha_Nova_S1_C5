"""Pre-submission checks: row-padding invariance, determinism, pickle round-trip, static leakage scan, timing."""
import sys, pickle, time, re, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'research')
from classeval import load_cls
from data_loader import load_period
path=sys.argv[1]
src=open(path).read()
bad=[r'shift\(\s*-', r'bfill', r'backfill', r'center\s*=\s*True', r'filtfilt', r'np\.roll', r'\[::-1\]', r'iloc\[\s*-?\d*\s*:\s*\]\s*\.\s*shift']
print('static scan:', {b: bool(re.search(b,src)) for b in bad})
C=load_cls(path); d=load_period('031'); F=d['features']; T=d['target']
m=C(); t0=time.time(); m.train(F.iloc[:50015], T.iloc[:50015]); print('train s', round(time.time()-t0,2))
t0=time.time(); P1=m.predict(F.iloc[10000:30000]); print('predict 20k rows s', round(time.time()-t0,2))
P2=m.predict(F.iloc[8000:32000])
a=P1.loc[20000:29999].values; b=P2.loc[20000:29999].values
print('padding max abs diff', np.abs(a-b).max(), 'rel', np.abs(a-b).max()/np.abs(a).max())
# reset-index padding variant (row numbers change, labels too)
P3=m.predict(F.iloc[8000:32000].reset_index(drop=True)); c=P3.iloc[12000:22000].values
print('padding+reset index max abs diff', np.abs(a-c).max())
P4=m.predict(F.iloc[10000:30000]); print('determinism', np.abs(P1.values-P4.values).max())
m2=pickle.loads(pickle.dumps(m)); P5=m2.predict(F.iloc[10000:30000]); print('pickle roundtrip', np.abs(P1.values-P5.values).max())
print('row sums max', np.abs(P1.sum(1)).max(), 'flat rows frac', (np.abs(P1).sum(1) < 1e-3*np.abs(P1).sum(1).median()).mean())
# with generate_features
m.generate_features(F); P6=m.predict(F.iloc[49215:]); m3=C(); m3.train(F.iloc[:50015], T.iloc[:50015]); P7=m3.predict(F.iloc[49215:])
print('gen vs nogen differ (expected yes):', np.abs(P6.values-P7.values).max()>0)
# shuffled-row robustness: permuted training batch must not crash
rng=np.random.default_rng(0); perm=rng.permutation(50015)
m4=C(); m4.train(F.iloc[:50015].iloc[perm].reset_index(drop=True), T.iloc[:50015].iloc[perm].reset_index(drop=True)); m4.predict(F.iloc[:50015].iloc[perm].reset_index(drop=True)); print('permuted train/predict OK')
m5=C(); m5.train(F.iloc[:900], T.iloc[:900]); m5.predict(F.iloc[:50]); print('tiny batch OK')
