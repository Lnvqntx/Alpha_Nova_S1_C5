import numpy as np
from util import dm
def lagged(A,l):
    out=np.empty_like(A); out[:l]=A[:1] if l>0 else A[:0]; out[l:]=A[:len(A)-l] if l>0 else A; return out
def mom(F1,m):  # sum of raw returns over 36*m hours
    s=np.zeros_like(F1)
    for k in range(m): s+=lagged(F1,36*k)
    return s
def resid_pca(V, R36hist, k):
    """V (T,N) vectors to residualize; R36hist: list of lagged 36h return matrices for covariance."""
    pass
