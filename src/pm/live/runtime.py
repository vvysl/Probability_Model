"""
Paused live side-edge runtime scaffold (Lucid / CrossTrade).

Does not consume a bar feed and does not POST orders. Use for wiring checks
and dry documentation only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pm.live.crosstrade import CrossTradeClient, CrossTradeConfig
from pm.policy.side_edge import SideEdgeQ90Policy


class LiveStatus(str, Enum):
    PAUSED_NO_BAR_FEED = "paused_no_bar_feed"
    DRY_RUN = "dry_run"
    # LIVE intentionally omitted until bar feed + parity gates pass.


@dataclass
class LiveRuntimeConfig:
    account_id: str = "LFE02585089670001"
    destination: str = "tradovate"
    prop: str = "lucid"
    paused: bool = True
    allow_crosstrade_post: bool = False
    notes: str = (
        "Live scaffold paused: Lucid is execution-only; independent bar "
        "vendor TBD. Never POST CrossTrade from this path yet."
    )


@dataclass
class LiveSideEdgeRuntime:
    policy: SideEdgeQ90Policy
    config: LiveRuntimeConfig = field(default_factory=LiveRuntimeConfig)
    xt: CrossTradeClient = field(
        default_factory=lambda: CrossTradeClient(CrossTradeConfig(enabled=False))
    )

    @property
    def status(self) -> LiveStatus:
        if self.config.paused or not self.config.allow_crosstrade_post:
            return LiveStatus.PAUSED_NO_BAR_FEED
        return LiveStatus.DRY_RUN

    def on_bar_close(self, p_up_calibrated: float) -> dict[str, Any]:
        """Evaluate policy on one calibrated prob — never sends orders."""
        decision = self.policy.decide(float(p_up_calibrated))
        return {
            "status": self.status.value,
            "paused": True,
            "decision": {
                "fire": decision.fire,
                "direction": decision.direction,
                "p_up": decision.p_up,
                "edge": decision.edge,
                "threshold": decision.threshold,
                "policy_id": decision.policy_id,
            },
            "order": None,
            "note": self.config.notes,
        }

    def place_from_decision(self, decision: dict[str, Any]) -> dict[str, Any]:
        """Hard refuse — live automation is out of scope until gates pass."""
        raise RuntimeError(
            "refusing CrossTrade PLACE: live runtime is paused "
            f"(status={self.status.value}, decision_fire={decision.get('fire')})"
        )
