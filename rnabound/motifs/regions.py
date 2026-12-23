# structure decomposition by pairs
# regions is used by forest, which bounds each piece
# exponential number of decompositions
# we mostly split t a helix apart from exterior loops
from dataclasses import dataclass
import numpy as np
from ..model import Model


def multiply(x, y):
    return np.minimum(1., np.nextafter(x*y, np.inf))


def order(m):
    return [v for v, c in enumerate(m.cols) if m.sites[c[0], 2] != -2]


@dataclass
class Part:
    root: int | None
    children: list
    local: Model
    columns: np.ndarray


def split(m, width, offset=0):
    if not width:
        yield Part(None, [], m, np.arange(len(m.cols)))
        return
    anchors = set()
    for i in sorted(m.ends):
        if m.ends.get(i-1) == m.ends[i]+1:
            continue
        j = i
        while m.ends.get(j+1) == m.ends[j]-1:
            j += 1
        if j-i+1 >= width:
            anchors.add(max(i, min(j, (j+i)//2+offset)))
    yield from cut(m, anchors)


def cut(m, anchors):
    parts, pending = [], {}
    for i in [*m.ends, None]:
        pending[i] = [t for k in m.kids[i] for t in pending[k]]
        if i in anchors or i is None:
            parts.append((i, pending[i]))
            pending[i] = [i]
    for root, children in parts:
        start, end = (0, m.n) if root is None else (root, m.ends[root]+1)
        sites, cuts = [], []
        for k in children:
            sites.extend(range(start, k))
            cuts.append(len(sites))
            sites.extend([k, None, None, None, m.ends[k]])
            start = m.ends[k]+1
        sites.extend(range(start, end))
        local = Model(''.join(m.target[t] if t is not None else '.' for t in sites),
                      root is not None, cuts)
        columns = np.array([m.at[sites[c[0]]] if sites[c[0]] is not None else -1 for c in local.cols])
        yield Part(root, children, local, columns)


def expand(rows, k, size):
    group = rows.repeat(size, axis=0)
    group[:, k] = np.tile(np.arange(1, size+1), len(rows))
    return group

def regions(m, span, offset=0, exterior=False):
    if not exterior or not m.kids[None]:
        yield from split(m, span, offset)
        return
    roots = m.kids[None]
    blocks = []
    for k in roots:
        if not blocks or k > blocks[-1][1]+2:
            blocks.append([k, m.ends[k]])
        else:
            blocks[-1][1] = m.ends[k]
    for j, (x, y) in enumerate(blocks):
        left = 0 if not j else (blocks[j-1][1]+x+1)//2
        right = m.n if j+1 == len(blocks) else (y+blocks[j+1][0])//2+1
        left, right = max(x-5, left), min(y+6, right)
        outer = Model(m.target[left:right])
        for p in split(outer, span, offset):
            if p.root is None:
                if left:
                    p.local.sites[0, 2] = -3
                if right < m.n:
                    p.local.sites[-1, 2] = -3
            cols = [m.at[left+outer.cols[c][0]] if c >= 0 else -1 for c in p.columns]
            yield Part(left+p.root if p.root is not None else -1-j,
                       [k+left for k in p.children], p.local, np.array(cols))
