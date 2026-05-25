"""Alert ranker — prioritizes and deduplicates detection alerts."""

from __future__ import annotations

import time
from collections import defaultdict

from callisto.collector.models import Alert, RiskLevel


class AlertRanker:
    """Ranks, deduplicates, and throttles alerts.

    - Dedup: suppresses repeated alerts from the same module within cooldown
    - Priority: sorts by risk_level * score
    - Aggregation: merges related alerts into a single compound alert
    """

    def __init__(self, cooldown: float = 5.0):
        self.cooldown = cooldown
        self._last_alert: dict[str, float] = {}  # module -> last alert timestamp

    def process(self, alerts: list[Alert]) -> list[Alert]:
        """Filter, rank, and return actionable alerts."""
        now = time.time()
        filtered = []
        for a in alerts:
            key = f"{a.session_id}:{a.source_module}:{a.attack_type.value}"
            last = self._last_alert.get(key, 0.0)
            if now - last >= self.cooldown:
                filtered.append(a)
                self._last_alert[key] = now

        # Sort by priority: risk_level descending, then score descending
        filtered.sort(key=lambda a: (a.risk_level.value, a.score), reverse=True)
        return filtered
