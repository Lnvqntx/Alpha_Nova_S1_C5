import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
f=lambda F: ewm(rank(-F[0]),72)
d,ids,ang,gf,r=evaluate_city(f); print(fmt(d), ids, ang.round(1))
f=lambda F: ewm(rank(-mom(F[0],3)),72)
d,ids,ang,gf,r=evaluate_city(f); print(fmt(d), ids, ang.round(1))
