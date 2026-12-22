# turns the target into search columns and prices every loop with turner 2004 energies
# analogy of a blueprint with a price list, unknown parts priced at their cheapest

from functools import lru_cache
from itertools import product
import numpy as np
import RNA

RNA.params_load_RNA_Turner2004()
MODEL_DETAILS = RNA.md()
MODEL_DETAILS.temperature, MODEL_DETAILS.dangles, MODEL_DETAILS.uniq_ML = 37.0, 2, 1
ENERGY_PARAMS = RNA.param(MODEL_DETAILS)
# what is N? N is a wilcard, meaning it represent a free decision
# It will become very very useful later!
BASES = 'NACGU'
PAIRS = ('NN', 'CG', 'GC', 'GU', 'UG', 'AU', 'UA')
CHOICES = {4: BASES, 6: PAIRS}

def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)

# returning vienna energies for loops. stack energy is an internal loop with 
# no unpaired bases 
def loop_energy(kind: str, num_unpaired, base_codes) -> int:
    left, right, *other = base_codes
    pair_type = MODEL_DETAILS.pair[left][right]
    if kind == 'H':
        loop_sequence = ''.join(BASES[code] for code in [left, *other, right])
        return RNA.E_Hairpin(num_unpaired, pair_type, other[0], other[-1], loop_sequence, ENERGY_PARAMS)
    if kind == 'I':
        left_unpaired, right_unpaired = num_unpaired
        reversed_inner_pair_type = MODEL_DETAILS.pair[other[1]][other[0]]
        return RNA.E_IntLoop(left_unpaired, right_unpaired, pair_type, reversed_inner_pair_type, *other[2:], ENERGY_PARAMS)
    if kind == 'E':
        return RNA.E_ExtLoop(pair_type, *other, ENERGY_PARAMS)
    return RNA.E_MLstem(pair_type, *other, ENERGY_PARAMS) + (ENERGY_PARAMS.MLclosing if kind == 'C' else 0)

# this is a bit fancy. But it allows us to create tables with best possible
# energy values for each loop in the structure with some bases fixed.
@lru_cache(512)
def loop_energy_table(kind: str, num_unpaired, variable_sizes, base_sources):
    table = np.empty(tuple(size + 1 for size in variable_sizes), np.int32)
    for row in product(*(range(1, size + 1) for size in variable_sizes)):
        base_codes = [-1 if variable < 0 else BASES.index(CHOICES[variable_sizes[variable]][row[variable]][side])
                      for variable, side in base_sources]
        table[row] = loop_energy(kind, num_unpaired, base_codes)
    for axis in range(len(variable_sizes)):
        before = (slice(None),) * axis
        after = (slice(1, None),) * (len(variable_sizes) - axis - 1)
        table[before + (0,) + after] = table[before + (slice(1, None),) + after].min(axis=axis)
    return table

def apply_edits(letters: list[str], edits) -> str:
    for positions, values in edits:
        for position, letter in zip(positions, values):
            letters[position] = letter
    return ''.join(letters)


# classic structure parser with a stack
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


# parsing loops & storage
class Target:
    def __init__(self, structure: str, closed: bool = False, cuts=()):
        # this is a hardcut off, it could be replaced with a bigger number but 
        # this method probably doesn't scale past 2k nt
        require(len(structure) <= 4096, 'invalid target structure')
        self.structure = structure
        self.closed = closed
        self.length = len(structure)
        self.partner_of = partners(structure)
        self.closing_partner = {left: right for right, left in enumerate(self.partner_of) if 0 <= left < right}
        self.kids: dict = {None: []}
        open_loops: list = [None]
        for position, partner in enumerate(self.partner_of):
            if partner > position:
                self.kids[open_loops[-1]].append(position)
                self.kids[position] = []
                open_loops.append(position)
            elif partner >= 0:
                open_loops.pop()

        self.cuts = frozenset(cuts)
        self.variables = [(position, partner) if partner > position else (position,)
                          for position, partner in enumerate(self.partner_of) if partner > position or partner < 0]
        self.variable_sizes = np.array([6 if len(positions) == 2 else 4 for positions in self.variables], np.int32)
        self.variable_at = {position: index for index, positions in enumerate(self.variables) for position in positions}
        self.sites = np.zeros((self.length, 4), np.int32)
        for index, positions in enumerate(self.variables):
            for side, position in enumerate(positions):
                self.sites[position] = index, 1 + side if len(positions) == 2 else 0, -1, positions[-1] if len(positions) == 2 else -1
        for left in self.cuts:
            right = self.closing_partner[left]
            self.sites[left, 2], self.sites[right, 2] = right, left
            self.sites[left + 1:right, 2] = -2
        self.loop_records, self.loop_energies = self._pack_loops()

    def _target_loops(self):
        for left, right in self.closing_partner.items():
            if left in self.cuts:
                continue
            inner_lefts = self.kids[left]
            if not inner_lefts:
                size = right - left - 1
                require(size >= 3, 'hairpin loop is less than 3 unpaired')
                inside = list(range(left + 1, right)) if size in (3, 4, 6) else [left + 1, right - 1]
                yield 'H', size, [left, right, *inside]
            elif len(inner_lefts) == 1:
                inner_left = inner_lefts[0]
                inner_right = self.closing_partner[inner_left]
                require((inner_left - left - 1) + (right - inner_right - 1) <= 30, 'internal loop larger than 30 unpaired')
                yield 'I', (inner_left - left - 1, right - inner_right - 1), [left, right, inner_left, inner_right,
                                                                             left + 1, right - 1, inner_left - 1, inner_right + 1]
            else:
                yield 'C', None, [right, left, right - 1, left + 1]
                for inner_left in inner_lefts:
                    inner_right = self.closing_partner[inner_left]
                    yield 'M', None, [inner_left, inner_right, inner_left - 1, inner_right + 1]
        if not self.closed:
            for left in self.kids[None]:
                right = self.closing_partner[left]
                yield 'E', None, [left, right, left - 1, right + 1]

    def _pack_loops(self):
        records, tables, offset = [], [], 0
        for kind, num_unpaired, positions in self._target_loops():
            scope = sorted({self.variable_at[position] for position in positions if position in self.variable_at})
            base_sources = tuple((scope.index(self.variable_at[position]), self.variables[self.variable_at[position]].index(position))
                                 if position in self.variable_at else (-1, 0) for position in positions)
            table = loop_energy_table(kind, num_unpaired, tuple(self.variable_sizes[scope]), base_sources)
            record = np.zeros(22, np.int32)
            record[:6] = 'HICME'.index(kind), min(positions[:2]), max(positions[:2]), offset, len(scope), 0
            if kind == 'I':
                record[5] = positions[2] * self.length + positions[3]
            record[6:6 + len(scope)] = scope
            record[14:14 + len(scope)] = np.array(table.strides) // table.itemsize
            records.append(record)
            tables.append(table.ravel())
            offset += table.size
        return np.array(records, np.int32).reshape(-1, 22), np.concatenate(tables) if tables else np.zeros(1, np.int32)

    def sequence_to_row(self, sequence: str):
        require(len(sequence) == self.length and not (set(sequence) - set(BASES[1:])), 'incompatible sequence')
        return np.array([CHOICES[size].index(''.join(sequence[position] for position in positions))
                         for positions, size in zip(self.variables, self.variable_sizes)], np.uint8)

    def row_to_sequence(self, row) -> str:
        return apply_edits([''] * self.length, [(positions, CHOICES[size][int(choice)])
                                                for positions, size, choice in zip(self.variables, self.variable_sizes, row)])
