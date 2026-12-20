# slighly over engineered centralized orchestrator. This avoids
# parallizing optimizers and solvers and instead allows for 
# modules to send work requests
# will simplify in future versions
# probably not worth to focus too much on
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
import time

_THREAD_STATE = threading.local()


class WorkLimit(Exception):
    """ work limit exception"""


class Budget:
    def __init__(self, limit_seconds: float = 0.0, *, deadline: float = 0.0, max_work: int = 0, _root=None):
        self.start_time = time.monotonic()
        self.deadline = deadline if deadline > 0.0 else (self.start_time + limit_seconds if limit_seconds > 0.0 else 0.0)
        self.max_work = max(0, int(max_work))
        self.work = 0
        self._root = self if _root is None else _root
        self._lock = threading.Lock() if _root is None else _root._lock

    @property
    def total_work(self) -> int:
        with self._lock:
            return self._root.work

    def charge(self, units: int) -> None:
        with self._lock:
            self._root.work += int(units)

    def elapsed(self) -> float:
        return time.monotonic() - self.start_time

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic()) if self.deadline > 0.0 else 0.0

    def expired(self) -> bool:
        return (self.max_work > 0 and self.total_work >= self.max_work) or (
            self.deadline > 0.0 and time.monotonic() >= self.deadline
        )

    def child(self, seconds: float) -> 'Budget':
        child_dl = (time.monotonic() + seconds) if seconds > 0.0 else self.deadline
        if self.deadline > 0.0 and (child_dl <= 0.0 or child_dl > self.deadline):
            child_dl = self.deadline
        return Budget(deadline=child_dl, max_work=self.max_work, _root=self._root)

    def fraction(self, share: float) -> 'Budget':
        return self.child(self.remaining() * share)


def as_budget(deadline) -> Budget:
    return deadline if isinstance(deadline, Budget) else Budget(deadline=float(deadline or 0.0))


def charge_work(units: int) -> None:
    if (active := getattr(_THREAD_STATE, 'budget', None)) is not None:
        active.charge(units)


@contextmanager
def time_limit(deadline):
    """Bind a thread-local Budget so C-kernel calls enforce deadlines and work caps."""
    previous = getattr(_THREAD_STATE, 'budget', None)
    budget = as_budget(deadline)
    if budget.deadline > 0.0 or budget.max_work > 0:
        if budget.expired():
            raise WorkLimit()
        _THREAD_STATE.budget = budget
    try:
        yield
    finally:
        _THREAD_STATE.budget = previous


def remaining_seconds() -> float:
    active = getattr(_THREAD_STATE, 'budget', None)
    if active is None:
        return 0.0
    if active.expired():
        raise WorkLimit()
    return active.remaining()


def active_budget() -> 'Budget | None':
    return getattr(_THREAD_STATE, 'budget', None)


def active_orchestrator() -> 'Orchestrator | None':
    return getattr(_THREAD_STATE, 'orchestrator', None)


class Orchestrator:
    def __init__(self, workers: int = 16, max_time_seconds: float = 0.0, max_work: int = 0):
        self.max_workers = max(1, int(workers))
        self.max_time_seconds = float(max_time_seconds)
        self.max_work = max(0, int(max_work))
        self.budget = Budget(self.max_time_seconds, max_work=self.max_work)
        self._free_workers = self.max_workers
        self._condition = threading.Condition()
        self._waiters: deque = deque()
        self._timing_lock = threading.Lock()
        self.stage_times: dict[str, float] = {}
        self.stage_calls: dict[str, int] = {}

    @property
    def free_workers(self) -> int:
        with self._condition:
            return self._free_workers

    def turn_budget(self, seconds: float, *, clamp_to_root: bool = True) -> Budget:
        if clamp_to_root:
            return self.budget.child(seconds)
        limit = min(seconds, self.max_time_seconds) if self.max_time_seconds > 0.0 else seconds
        return Budget(limit, max_work=self.max_work, _root=self.budget)

    @contextmanager
    def activate(self):
        previous = getattr(_THREAD_STATE, 'orchestrator', None)
        _THREAD_STATE.orchestrator = self
        try:
            yield self
        finally:
            _THREAD_STATE.orchestrator = previous

    @contextmanager
    def lease_workers(self, requested: int | None = None, *, min_workers: int = 1):
        want = self.max_workers if requested is None else max(1, int(requested))
        owned = getattr(_THREAD_STATE, 'owned_workers', 0)
        if owned > 0:
            extra = 0
            if want > owned:
                with self._condition:
                    if not self._waiters:
                        extra = min(want - owned, self._free_workers)
                        self._free_workers -= extra
            _THREAD_STATE.owned_workers = owned + extra
            try:
                yield min(want, owned + extra)
            finally:
                _THREAD_STATE.owned_workers = owned
                if extra > 0:
                    with self._condition:
                        self._free_workers = min(self.max_workers, self._free_workers + extra)
                        self._condition.notify_all()
            return

        need = min(max(1, int(min_workers)), self.max_workers, want)
        ticket = object()
        with self._condition:
            self._waiters.append(ticket)
            try:
                while self._waiters[0] is not ticket or self._free_workers < need:
                    self._condition.wait()
                granted = min(want, self._free_workers)
                self._free_workers -= granted
            finally:
                self._waiters.remove(ticket)
                self._condition.notify_all()
        _THREAD_STATE.owned_workers = granted
        try:
            yield granted
        finally:
            _THREAD_STATE.owned_workers = 0
            if granted > 0:
                with self._condition:
                    self._free_workers = min(self.max_workers, self._free_workers + granted)
                    self._condition.notify_all()

    def run_parallel(self, task_fn, items: list, *, max_parallel: int | None = None) -> list:
        desired = len(items) if max_parallel is None else min(len(items), max(1, int(max_parallel)))
        if desired <= 1 or self.max_workers <= 1:
            return [task_fn(item) for item in items]
        with self.lease_workers(desired, min_workers=1) as granted:
            if granted <= 1:
                return [task_fn(item) for item in items]

            parent_budget = getattr(_THREAD_STATE, 'budget', None)

            def wrapped(item):
                _THREAD_STATE.owned_workers = 1
                _THREAD_STATE.budget = parent_budget
                try:
                    with self.activate():
                        return task_fn(item)
                finally:
                    _THREAD_STATE.owned_workers = 0
                    _THREAD_STATE.budget = None

            with ThreadPoolExecutor(max_workers=granted) as executor:
                return [future.result() for future in [executor.submit(wrapped, item) for item in items]]

    @contextmanager
    def track(self, stage_name: str):
        started = time.monotonic()
        try:
            yield
        finally:
            elapsed = time.monotonic() - started
            with self._timing_lock:
                self.stage_times[stage_name] = self.stage_times.get(stage_name, 0.0) + elapsed
                self.stage_calls[stage_name] = self.stage_calls.get(stage_name, 0) + 1

    def timing_summary(self) -> dict[str, float]:
        with self._timing_lock:
            return {name: round(seconds, 2) for name, seconds in self.stage_times.items()}
