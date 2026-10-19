import sys; sys.path.insert(0,'research')
import fastfull as ff; ff.load(31)
from fastfull import ewm_np, START
from util import xsc_series
import numpy as np
T=ff.Z['T']
print('feature   IC_raw  IC_ewm168  thirds(ewm168)')
for k in [k for k in ff.Z.files if k not in ('X','T')]:
    a=ff.Z[k].astype(np.float64); s=ewm_np(a,168)
    ic=xsc_series(a[START:],T[START:]); ics=xsc_series(s[START:],T[START:])
    th=[np.nanmean(x) for x in np.array_split(ics,3)]
    print(f'{k:10s} {np.nanmean(ic):+.4f} {np.nanmean(ics):+.4f}', ' '.join(f'{x:+.4f}' for x in th), flush=True)
