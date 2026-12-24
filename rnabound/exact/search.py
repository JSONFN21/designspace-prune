# the most interesting part of this package
# this aim of this file is to prove the current sequence is max_x(P(x|y))
# the machinery is alreay there now we just need to prune!
# will explain more later
from dataclasses import dataclass
from time import monotonic
import numpy as np
from ..motifs.regions import expand, order, cut
from .._native.numeric import evaluate


MAX_WIDTH = 350000
@dataclass
class Trial:
    path: list
    upper: float = 1.
    nodes: int = 0
    sample: np.ndarray | None = None

def choose(m, rows, cols, bar, workers, power):
    sample = rows[::max(1, len(rows)//20)][:24]
    sizes = m.dims[cols]*len(sample)
    group = np.concatenate([expand(sample, k, m.dims[k]) for k in cols])
    u = evaluate(m, group, workers)
    residual = np.maximum(0, u-bar)**power
    loss = np.add.reduceat(residual, np.cumsum(sizes)-sizes)/sizes
    return cols[int(loss.argmin())], len(group)

def windows(m):
    for i,children in m.kids.items():
        if i is None or len(children)!=1:
            continue
        j = children[0]
        if len(m.kids[j])!=1:
            continue
        k = m.kids[j][0]
        if j-i+m.ends[i]-m.ends[j]==2 or k-j+m.ends[j]-m.ends[k]==2:
            continue
        a = i-1 if m.ends.get(i-1)==m.ends[i]+1 else i
        b = k+1 if m.ends.get(k+1)==m.ends[k]-1 else k
        yield next(p for p in cut(m,{a,b}) if p.root==a)

def search(m, bar, workers, width, deadline=float('inf'), power=.3, prefix=()):
    rows = np.zeros((1, len(m.cols)), np.uint8)
    cols = order(m)
    parked, result = 0., Trial([])
    while len(rows) and cols and monotonic() < deadline:
        if len(result.path) < len(prefix):
            k, cost = prefix[len(result.path)], 0
        else:
            k, cost = choose(m, rows, cols, bar, workers, power)
        cols.remove(k)
        group = expand(rows, k, m.dims[k])
        upper = np.empty(len(group))
        for i in range(0, len(group), 50000):
            if monotonic() >= deadline:
                return result
            upper[i:i+50000] = evaluate(m, group[i:i+50000], workers)
        result.nodes += cost+len(group)
        result.path.append(k)
        result.upper = max(parked, float(upper.max()))
        take = np.flatnonzero(upper > bar)
        if len(take) > width:
            take = take[np.argpartition(-upper[take], width-1)[:width]]
        result.sample = group[[upper.argmax()]]
        upper[take] = 0.
        parked = max(parked, float(upper.max()))
        rows = group[take]
    return result

def replay(m, path, bar, workers):
    valid = set(order(m))
    if any(type(k) is not int or k not in valid for k in path) or len(set(path)) != len(path):
        return False
    if bar == 1:
        return True
    rows = np.zeros((1, len(m.cols)), np.uint8)
    for k in path:
        if len(rows) > MAX_WIDTH:
            return False
        group = expand(rows, k, m.dims[k])
        rows = group[evaluate(m, group, workers) > bar]
        if not len(rows):
            return True
    return False







































