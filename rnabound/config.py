#configuration file
from dataclasses import dataclass
import math
from rnabound import model 





@dataclass(frozen=True)
class Config:
    #sets a soft budget for total solve time. 0 is unlimited
    max_time_seconds: float = 1800.0
    max_work: int = 0    
    workers: int = 16
    step_seconds: float = 15.0
    patience: int = 3
    table_log10_size: float = 10.0
    max_rows: int = 2_000_000
    probe_count: int = 4
    random_seed: int = 0
    extend_if_improving: bool = True
    extend_min_improvement: float = 0.01

    def __post_init__(self):
        model.require(min(self.workers, self.patience, self.max_rows, self.probe_count) >= 1 and self.max_work >= 0,
                      'workers, patience, max_rows, probe_count must be >= 1 and max_work >= 0')
        model.require(math.isfinite(self.max_time_seconds) and self.max_time_seconds >= 0,
                      'max_time_seconds must be finite and >= 0')
        model.require(math.isfinite(self.step_seconds) and self.step_seconds > 0
                      and math.isfinite(self.table_log10_size) and self.table_log10_size > 0,
                      'step_seconds and table_log10_size must be finite and > 0')
        model.require(math.isfinite(self.extend_min_improvement) and 0.0 <= self.extend_min_improvement < 1.0,
                      'extend_min_improvement must be in [0, 1)')





