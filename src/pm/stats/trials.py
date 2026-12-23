"""Append-only log of every evaluation on held-out data; its length is the n_trials for the deflated Sharpe."""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

FIELDS = ["date", "study", "period", "variants", "sharpe", "deflated_sharpe", "trades", "passed", "note"]


class TrialLog:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(newline="") as f:
            return list(csv.DictReader(f))

    def n_trials(self, study: str | None = None) -> int:
        """Total variants evaluated (all studies, or one)."""
        return sum(int(r.get("variants") or 1) for r in self.rows() if study is None or r["study"] == study)

    def add(self, study: str, period: str, variants: int = 1, sharpe=None, deflated_sharpe=None,
            trades=None, passed=None, note: str = "") -> None:
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({"date": dt.date.today().isoformat(), "study": study, "period": period, "variants": variants,
                        "sharpe": sharpe, "deflated_sharpe": deflated_sharpe, "trades": trades,
                        "passed": passed, "note": note})
