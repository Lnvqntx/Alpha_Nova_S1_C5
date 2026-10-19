import sys; sys.path.insert(0,'research')
from harness import *; from util import *; from feat import lagged, mom
from exp8 import base
import numpy as np
print('hist', fmt(evaluate(lambda F: ewm(base(F),72))))
print('nohist', fmt(evaluate(lambda F: ewm(base(F),72),hist=False)))
