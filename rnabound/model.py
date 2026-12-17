# define a rule book file, that decides energy model, vocab, clock and rounding rules
# analogy of a police

from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path
import time
import numpy as np
import RNA

RNA.params_load_RNA_Turner2004()
RT = Decimal('0.6163207755')
RT_F = float(RT)
MD = RNA.md()
MD.temperature, MD.dangles, MD.uniq_ML = 37.0, 2, 1
IP = RNA.param(MD)
BASES = tuple('AGCU')
PAIRS = ('AU', 'UA', 'CG', 'GC', 'GU', 'UG')
PAIRS_SET = set(PAIRS)





