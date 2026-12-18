# define a rule book file, that decides energy model, vocab, clock and rounding rules
# analogy of a police

from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import enum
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
RT_FLOAT = float(RT)
MODEL_DETAILS = RNA.md()
MODEL_DETAILS.temperature, MODEL_DETAILS.dangles, MODEL_DETAILS.uniq_ML = 37.0, 2, 1
ENERGY_PARAMS = RNA.param(MODEL_DETAILS)
BASES = tuple('ACGU')
PAIRS = ('AU', 'UA', 'CG', 'GC', 'GU', 'UG')
PAIR_SET = set(PAIRS)
LOG10_PAIR_CHOICES, LOG10_BASE_CHOICES = math.log10(6), math.log10(4)
EXACT_TOLERANCE = Fraction(1, 10**9)
WEIGHT_TABLE_MIN_ENERGY, WEIGHT_TABLE_MAX_ENERGY = -20000, 5000
PAIR_TYPE_MATRIX = [[MODEL_DETAILS.pair[base_a][base_b] for base_b in range(5)] for base_a in range(5)]
REVERSE_PAIR_TYPE = [MODEL_DETAILS.rtype[pair_type] for pair_type in range(8)]
_ACTIVE_BUDGET = None

class WorkLimit(Exception):
    "This exception is raised when a stage hits its buget limit"

def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)

# proving hi == lo is difficult because of numerical inaccuracy, so we need some relative tolerance
# absolute difference is a trap and prove exact for many undesignable puzzles
# slack of 9 decimal places more than enough
def exact_gap_ok(lo: Fraction, hi: Fraction) -> bool:
    return hi == lo or (lo > 0 and hi - lo < EXACT_TOLERANCE * lo)

# we need to round the upper fraction of partition function (weight) upwards 
# todo this we use numpy nextafter instead of swicthing rounding mode!
def multiply_round_up(x, y):
    return np.minimum(1.0, np.nextafter(np.multiply(x,y), np.inf))

def product_round_up(values) -> float:
    result = 1.0
    for value in values:
        result = float(multiply_round_up(result, value))
    return result

# calculate boltzman weight lo and hi for a given (y,x) pair where
# y is structure and x is sequence
@lru_cache(None)
def boltzmann_weight_bounds(energy: int) -> tuple[Fraction, Fraction]:
    with localcontext() as context:
        context.prec, context.rounding = 80, ROUND_FLOOR
        lo = Fraction((-Decimal(energy) / (100*RT)).exp().next_minus())
        context.rounding = ROUND_CEILING
        hi = Fraction((-Decimal(energy)/ (100*RT)).exp().next_plus())
    return lo, hi

def lower_weight_float(energy: int) -> float:
    return math.nextafter(float(boltzmann_weight_bounds(energy)[0]), 0.0)

def write_json_atomically(path, obj):
    final_path = Path(path)
    temp_path = final_path.with_suffix(final_path.suffix + '.tmp')
    temp_path.write_text(json.dumps(obj, indent=1))
    temp_path.replace(final_path)

#class declaration to keep accurate track of time
class Budget:
    def __init__(self, limit_seconds: float = 0.0, *, deadline: float = 0.0, max_work: int = 0, _root=None):
        self.start_time = time.monotonic()
        self.deadline = deadline if deadline > 0.0 else (self.start_time + limit_seconds if limit_seconds > 0.0 else 0.0)
        self.max_work, self.work = max(0, int(max_work)), 0 
        self._root = self if _root is None else _root

    @property
    def total_work(self) -> int:
        return self._root.work

    def charge(self, units: int):
        self._root.work += int(units)

    def elapsed(self) -> float:
        return time.monotonic() - self.start_time

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic()) if self.deadline > 0.0 else 0.0

    def expired(self) -> bool:
        return (self.max_work > 0 and self._root.work >= self.max_work) or (
            self.deadline > 0.0 and time.monotonic() >= self.deadline)

    def child(self, seconds: float) -> 'Budget':
        child_deadline = (time.monotonic() + seconds) if seconds > 0.0 else self.deadline
        if self.deadline > 0.0 and (child_deadline <= 0.0 or child_deadline > self.deadline):
            child_deadline = self.deadline
        return Budget(deadline=child_deadline, max_work=self.max_work, _root=self._root)

    def fraction(self, share: float) -> 'Budget':
        return self.child(self.remaining() * share)
    


def as_budget(deadline) -> Budget:
    return deadline if isinstance(deadline, Budget) else Budget(deadline=float(deadline or 0.0))


def charge_work(units: int):
    if _ACTIVE_BUDGET is not None:
        _ACTIVE_BUDGET.charge(units)


@contextmanager
def time_limit(deadline):
    global _ACTIVE_BUDGET
    previous_budget, budget = _ACTIVE_BUDGET, as_budget(deadline)
    if budget.deadline > 0.0 or budget.max_work > 0:
        if budget.expired():
            raise WorkLimit()
        _ACTIVE_BUDGET = budget
    try:
        yield
    finally:
        _ACTIVE_BUDGET = previous_budget


def remaining_seconds() -> float:
    budget = _ACTIVE_BUDGET
    if budget is None:
        return 0.0
    if budget.expired():
        raise WorkLimit()
    return budget.remaining()


# this is very important, as it start rnabound from a dummy design 
# design has GC for paired and A for unpaired
def default_seed(target: str) -> str:
    return target.translate(str.maketrans('().', 'GCA'))

def apply_edits(letters: list[str], edits) -> str:
    for positions, values in edits:
        for position, letter in zip(positions, values):
            letters[position] = letter
    return ''.join(letters)


# classic structure parser
def partners(structure: str) -> list[int]:
    open_positions, partner_of = [], [-1] * len(structure)
    for position, char in enumerate(structure):
        if char == '(':
            open_positions.append(position)
        elif char == ')':
            require(bool(open_positions), 'unbalanced structure')
            opening_position = open_positions.pop()
            partner_of[position], partner_of[opening_position] = opening_position, position
    require(not open_positions, 'unbalanced structure')
    return partner_of

def compatible(sequence: str, target: str) -> bool:
    return (isinstance(sequence, str) and len(sequence) == len(target) and not (set(sequence) - set(BASES))
            and all(sequence[left] + sequence[right] in PAIR_SET for left, right in enumerate(partners(target)) if right > left))


# parsing loops
class Target:
    def __init__(self, structure: str):
        require(bool(structure) and not (set(structure) - set('.()')) and len(structure) >= 5, 'invalid target structure')
        self.structure = structure
        self.length = len(structure)
        self.partner_of = partners(structure)
        self.pairs = [(left, right) for left, right in enumerate(self.partner_of) if right > left]
        self.kids: dict = {None: []}
        self.parent: dict = {}
        self.owner: dict = {}
        open_loops: list = [None]
        for position, partner in enumerate(self.partner_of):
            current_loop = open_loops[-1]
            self.owner[position] = current_loop
            if partner > position:
                pair = (position, partner)
                self.kids[current_loop].append(pair)
                self.parent[pair] = current_loop
                self.kids[pair] = []
                self.owner[position] = pair
                open_loops.append(pair)
            elif partner >= 0:
                open_loops.pop()
        self.roots = self.kids[None]

        for left, right in self.pairs:
            inner_pairs = self.kids[left, right]
            require(bool(inner_pairs) or right - left - 1 >= 3, 'hairpin loop is less than 3 unpaired')
            require(len(inner_pairs) != 1 or (inner_pairs[0][0] - left - 1) + (right - inner_pairs[0][1] - 1) <= 30, 'internal loop larger than 30 unpaire ')

        self.variables = [(((position, partner), PAIRS) if partner > position else ((position,), BASES)) for position, partner in enumerate(self.partner_of) if partner > position or partner < 0]
        self.variable_at = {position: index for index, (positions, _) in enumerate(self.variables) for position in positions}
        self.region_cache: dict = {}

    def row_to_sequence(self, row) -> str:
        return apply_edits(['A'] * self.length, [(positions, choices[max(0, int(row[index]))]) for index, (positions, choices) in enumerate(self.variables)])

@lru_cache(8)
def ensemble(sequence: str):
    gc_count = sequence.count('G') + sequence.count('C')
    energy_estimate = -0.9 * gc_count - 0.15 * (len(sequence) - gc_count)
    fold = RNA.fold_compound(sequence, MODEL_DETAILS)
    fold.exp_params_rescale(energy_estimate)
    if not (math.isfinite(ensemble_energy := fold.pf()[1]) and abs(ensemble_energy - energy_estimate) <= 150.0):
        fold = RNA.fold_compound(sequence, MODEL_DETAILS)
        fold.exp_params_rescale(fold.mfe()[1])
        fold.pf()
    return fold






