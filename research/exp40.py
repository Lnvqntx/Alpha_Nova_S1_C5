import sys; sys.path.insert(0,'research')
from fastfull import *
import fastfull; fastfull.load(31); Z=fastfull.Z
keys=[k for k in Z.files if k not in ('X','T')]
print('feature   net  gross  thirds(net)   [span 168]')
for k in keys:
    print(f'{k:10s}', *stats(fixed({k:1},168)), flush=True)
