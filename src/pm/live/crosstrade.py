"""
CrossTrade client stub.

**Paused:** this module must never POST to CrossTrade from the research path
until an independent bar feed + dry-run parity are approved. Secrets stay in
env vars (``CROSSTRADE_KEY``, ``CROSSTRADE_WEBHOOK_URL``) — never commit them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CrossTradeConfig:
    webhook_url_env: str = "CROSSTRADE_WEBHOOK_URL"
    api_key_env: str = "CROSSTRADE_KEY"
    destination: str = "tradovate"
    enabled: bool = False


class CrossTradeClient:
    """Order transport stub. Refuses to POST while paused/disabled."""

    def __init__(self, cfg: CrossTradeConfig | None = None) -> None:
        self.cfg = cfg or CrossTradeConfig()

    def credentials_present(self) -> bool:
        return bool(os.environ.get(self.cfg.webhook_url_env)) and bool(
            os.environ.get(self.cfg.api_key_env)
        )

    def place(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(
            "CrossTrade POST is paused in Probability_Model "
            "(no live bar feed / dry-run parity). payload keys="
            f"{sorted(payload.keys())}"
        )

    def flatten(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(
            "CrossTrade FLATTEN is paused in Probability_Model "
            f"(payload keys={sorted(payload.keys())})"
        )
