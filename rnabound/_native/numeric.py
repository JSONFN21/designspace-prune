# communicator between python and c
import ctypes as c
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import RNA
from ..model import MD, PARAM

RT = Decimal('61.63207755')
OFFSET = 40000
UPPER, RANK, ZLO, ZHI = range(4)
INT, PTR = c.c_int, c.c_void_p


def weight(e, above):
    if not e:
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 80, ROUND_CEILING if above else ROUND_FLOOR
        z = (-Decimal(int(e)) / RT).exp()
        return z.next_plus() if above else z.next_minus()


def table(above):
    a = np.ones(2*OFFSET+1)
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 80, ROUND_CEILING if above else ROUND_FLOOR
        for sign in (1, -1):
            step, v = weight(sign, above), Decimal(1)
            for i in range(1, OFFSET+1):
                v *= step
                a[OFFSET+sign*i] = float(v)
    return np.nextafter(a, math.inf if above else 0.)


class Problem(c.Structure):
    _fields_ = [(x, INT) for x in ('n', 'width', 'closed', 'nf', 'scale')] + [
        (x, PTR) for x in ('sites', 'factors', 'costs', 'ex_start', 'hints')]


@lru_cache(1)
def library():
    src = Path(__file__).with_name('partition.c')
    flags = ['-std=c11', '-O3', '-shared', '-fPIC', '-frounding-math', '-fno-fast-math', '-ffp-contract=off']
    if sys.platform == 'linux':
        flags.append('-fopenmp')
    elif sys.platform == 'darwin' and (Path(sys.prefix)/'lib/libomp.dylib').exists():
        libdir = Path(sys.prefix)/'lib'
        flags += ['-Xpreprocessor', '-fopenmp', f'-L{libdir}', f'-Wl,-rpath,{libdir}', '-lomp']
    abi = (sys.platform,os.uname().machine,os.confstr('CS_GNU_LIBC_VERSION') if sys.platform=='linux' else '')
    key = hashlib.sha256(src.read_bytes()+str((flags,abi)).encode()).hexdigest()[:16]
    path = src.with_name(f'_dp_{key}.so')
    if not path.exists():
        tmp = path.with_suffix(f'.{os.uname().nodename}.{os.getpid()}.tmp')
        subprocess.run(['cc', *flags, str(src), '-o', str(tmp), '-lm'], check=True)
        tmp.replace(path)
    lib, native = c.CDLL(str(path)), c.CDLL(RNA._RNA.__file__)
    lib.initialize.argtypes = [PTR]*5+[INT, INT, PTR, PTR]
    lib.evaluate.argtypes = [PTR, INT, PTR, INT, INT, PTR]
    lib.lo, lib.hi = table(False), table(True)
    if not np.all((0 < lib.lo) & (lib.lo <= lib.hi) & np.isfinite(lib.hi)):
        raise ArithmeticError('Invalid directed weight interval')
    rc = lib.initialize(int(PARAM.this), native.vrna_E_hairpin, native.vrna_E_internal,
                        native.vrna_E_exterior_stem, native.vrna_E_multibranch_stem,
                        PARAM.MLclosing, -90, lib.lo.ctypes.data, lib.hi.ctypes.data)
    if rc:
        raise RuntimeError(f'Incompatible energy model or floating point environment ({rc})')
    return lib


def problem(m, scale=None):
    if scale is None:
        scale = 2 if len(m.ends) > 450 else int(m.n > 330)
    if scale not in (0, 1, 2, 3):
        raise ValueError("Invalid partition scale")
    return Problem(m.n, len(m.cols), m.closed, len(m.factors), scale,
                   m.sites.ctypes.data, m.factors.ctypes.data, m.costs.ctypes.data)


def checked(m, rows):
    a = np.asarray(rows)
    if (a.ndim != 2 or a.shape[1] != len(m.cols) or a.dtype.kind not in 'iu'
            or np.any(a < 0) or np.any(a > m.dims) or len(a) >= 2**31):
        raise ValueError('Invalid family matrix')
    return np.ascontiguousarray(a, dtype=np.uint8)


def evaluate(m, rows, workers=1, mode=UPPER, scale=None, _bounds=None):
    rows = checked(m, rows)
    if mode not in range(4) or type(workers) is not int or workers < 1 or (mode != UPPER and np.any(rows == 0)):
        raise ValueError('Invalid evaluation mode, incomplete rows or worker count')
    out = np.empty(len(rows))
    p = problem(m, scale)
    if _bounds is not None:
        starts, hints = _bounds
        if (mode != UPPER or m.closed or m.cuts or starts.dtype != np.int32 or hints.dtype != np.float64
                or starts.shape != (m.n,) or hints.shape != (len(rows),2*m.n)
                or not starts.flags.c_contiguous or not hints.flags.c_contiguous
                or np.any(starts < 0) or np.any(starts > np.arange(m.n))):
            raise ValueError('Invalid segment data')
        p.ex_start, p.hints = starts.ctypes.data, hints.ctypes.data
    if len(rows) and library().evaluate(c.byref(p), len(rows), rows.ctypes.data,
                                       min(len(rows), workers), mode, out.ctypes.data):
        raise RuntimeError('Partition evaluation failed')
    if mode == RANK and scale is None and len(rows) and np.any(~np.isfinite(out)):
        for shift in (1, 2, 0, 3):
            bad = np.flatnonzero(~np.isfinite(out))
            if not len(bad):
                break
            if shift != p.scale:
                out[bad] = evaluate(m, rows[bad], workers, RANK, shift)
        out = np.where(np.isfinite(out), out, -1e300)
    return out


def score(m, row):
    if m.closed or m.cuts:
        raise ValueError('Expected a full target')
    seq = m.sequence(checked(m, [row])[0])
    fc = RNA.fold_compound(seq, MD, RNA.OPTION_EVAL_ONLY)
    e = fc.eval_structure_pt(RNA.ptable(m.target))
    for shift in dict.fromkeys((problem(m).scale, 1, 2, 0, 3)):
        lo, hi = (evaluate(m, [row], mode=k, scale=shift)[0] for k in (ZLO, ZHI))
        if 0 < lo <= hi < math.inf:
            scale = 1 << (shift*m.n)
            lower = Fraction(weight(e, False)) / (Fraction(hi)*scale)
            upper = min(Fraction(1), Fraction(weight(e, True)) / (Fraction(lo)*scale))
            if lower <= upper and (1e-250 < lo <= hi < 1e250 or upper-lower < lower/10**10):
                return lower, upper
    raise ArithmeticError('Partition sum outside the supported range')


def exact(lower, upper):
    return 0 <= lower <= upper <= 1 and (lower == upper or (upper-lower)*10**9 < lower)
