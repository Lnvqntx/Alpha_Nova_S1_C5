"""Summarise gate dumps: python gsum.py tag1 tag2 ... (cal dir from argv[1] if it is a dir)"""
import sys, glob, os, numpy as np
d=sys.argv[1]; tags=sys.argv[2:]
for t in tags:
    rows=[]
    for f in sorted(glob.glob(f'{d}/{t}_[0-9][0-9][0-9].npy')):
        a=np.load(f); r=a[0,0]; n=a[1:,0]; z=(r-n.mean())/n.std()
        rows.append((f[-7:-4], r, n.mean(), n.std(), z, (r-n.max())/n.std()))
    print(t, '  '.join('%s z%.1f gap%+.1f real%.4f'%(m,z,g,r) for m,r,nm,sd,z,g in rows), '| min z %.1f'%min(x[4] for x in rows) if rows else '')
