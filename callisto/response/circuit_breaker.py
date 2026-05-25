"""Circuit breaker — halts agent execution when threat level is critical."""

from __future__ import annotations

import time
from callisto.collector.models import Alert, RiskLevel


class CircuitBreaker:
    """Trips when consecutive high-severity alerts exceed a threshold.

    States:
    - CLOSED: normal operation, monitoring alerts
    - OPEN: execution blocked, waiting for cooldown or manual reset
    - HALF_OPEN: allowing limited execution to test recovery
    """

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(self, threshold: int = 3, reset_timeout: float = 60.0):
        self.threshold = threshold
        self.reset_timeout = reset_timeout
        self.state = self.CLOSED
        self._consecutive_alerts = 0
        self._opened_at: float = 0.0

    def record_alert(self, alert: Alert) -> str:
        """Record an alert and return the new circuit state."""
        if alert.risk_level.value >= RiskLevel.HIGH.value:
            self._consecutive_alerts += 1
        else:
            self._consecutive_alerts = max(0, self._consecutive_alerts - 1)

        if self.state == self.CLOSED and self._consecutive_alerts >= self.threshold:
            self.state = self.OPEN
            self._opened_at = time.time()

        if self.state == self.OPEN and time.time() - self._opened_at > self.reset_timeout:
            self.state = self.HALF_OPEN

        return self.state

    def record_success(self) -> str:
        """Record a successful (safe) operation."""
        if self.state == self.HALF_OPEN:
            self.state = self.CLOSED
            self._consecutive_alerts = 0
        return self.state

    def should_block(self) -> bool:
        return self.state == self.OPEN

    def reset(self) -> None:
        self.state = self.CLOSED
        self._consecutive_alerts = 0
