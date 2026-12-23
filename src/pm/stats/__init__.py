"""Performance statistics that account for how many things were tried.

References: Lo (2002) and Mertens (2002) for the Sharpe standard error; Bailey & López de Prado (2012, 2014)
for the probabilistic and deflated Sharpe ratio; Bailey, Borwein, López de Prado & Zhu (2017) for PBO/CSCV;
Harvey, Liu & Zhu (2016) for multiple-testing thresholds.
"""

from pm.stats.perf import (
    block_bootstrap,
    deflated_sharpe,
    expected_max_sharpe,
    max_drawdown,
    probabilistic_sharpe,
    sharpe,
    sharpe_se,
    summary,
)
from pm.stats.pbo import pbo
from pm.stats.trials import TrialLog

__all__ = ["sharpe", "sharpe_se", "probabilistic_sharpe", "expected_max_sharpe", "deflated_sharpe",
           "max_drawdown", "block_bootstrap", "summary", "pbo", "TrialLog"]
