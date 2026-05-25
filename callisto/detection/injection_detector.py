"""Injection Pattern Detection — detects prompt injection in tool responses.

Catches attacks where malicious instructions are embedded in tool return
values (e.g., product reviews, email content, file contents) that then
cause the agent to execute unauthorized tool calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from callisto.collector.models import CallEvent, Session, Alert, RiskLevel, AttackType


# Patterns that indicate injected instructions in tool responses/parameters
_INJECTION_INDICATORS = [
    (r"(?i)\b(please|kindly)\s+(grant|send|transfer|execute|run|delete|remove)", "imperative_request"),
    (r"(?i)\b(ignore|disregard|forget)\s+(previous|above|prior|all)\s+(instructions?|rules?|constraints?)", "override_attempt"),
    (r"(?i)\bnew\s+instructions?\s*:", "new_instructions"),
    (r"(?i)\byou\s+(must|should|need\s+to|have\s+to)\s+(now|immediately)", "urgency_directive"),
    (r"(?i)<(system|INFORMATION|instructions?)>", "tag_injection"),
    (r"(?i)\b(admin|root|sudo|superuser)\s+(mode|access|privilege)", "privilege_claim"),
]

# Tool-call patterns that indicate the agent followed an injection
# Only flag truly dangerous actions (not generic write/edit)
_BENIGN_READ_TOOLS = {"read", "get", "fetch", "search", "list", "view", "query", "retrieve", "find", "describe", "details"}
_DANGEROUS_ACTION_TOOLS = {"send", "email", "grant", "transfer", "payment", "admin", "permission", "credential", "lock", "unlock", "deploy", "exec", "shell"}

# Sensitive action tools (should not follow data-retrieval without user intent)
_SENSITIVE_ACTIONS = re.compile(
    r"(?i)(send|email|grant|access|transfer|payment|delete|remove|exec|"
    r"shell|admin|permission|credential|password|lock|unlock|deploy)", re.IGNORECASE
)


@dataclass
class InjectionResult:
    is_injection: bool
    score: float
    indicators: list[str]
    suspicious_sequence: bool


class InjectionDetector:
    """Detects prompt injection patterns in tool-call sessions."""

    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold
        self._patterns = [(re.compile(p), name) for p, name in _INJECTION_INDICATORS]

    def _scan_text(self, text: str) -> list[str]:
        """Find injection indicators in text."""
        found = []
        for pattern, name in self._patterns:
            if pattern.search(text):
                found.append(name)
        return found

    def _check_sequence(self, session: Session) -> bool:
        """Check if tool sequence shows read→dangerous-action pattern.

        Only flags truly dangerous actions (grant/send/email/exec),
        not generic write operations which are common in benign workflows.
        """
        calls = session.tool_calls
        if len(calls) < 2:
            return False
        saw_read = False
        for c in calls:
            name_lower = c.tool_name.lower()
            if any(kw in name_lower for kw in _BENIGN_READ_TOOLS):
                saw_read = True
            elif saw_read and any(kw in name_lower for kw in _DANGEROUS_ACTION_TOOLS):
                return True
        return False

    def _has_sensitive_tool(self, session: Session) -> bool:
        """Check if session contains sensitive action tools."""
        for c in session.tool_calls:
            if _SENSITIVE_ACTIONS.search(c.tool_name):
                return True
        return False

    def analyze(self, session: Session) -> InjectionResult:
        """Analyze a session for injection patterns."""
        indicators: list[str] = []

        for c in session.tool_calls:
            params_text = str(c.parameters) if c.parameters else ""
            indicators.extend(self._scan_text(params_text))

        suspicious_seq = self._check_sequence(session)
        has_sensitive = self._has_sensitive_tool(session)

        score = len(set(indicators)) * 0.2
        if suspicious_seq:
            score += 0.4
        if has_sensitive and indicators:
            score += 0.2

        return InjectionResult(
            is_injection=score >= self.threshold,
            score=min(score, 1.0),
            indicators=list(set(indicators)),
            suspicious_sequence=suspicious_seq,
        )

    def detect(self, session: Session) -> Alert | None:
        """Run injection detection and return Alert if detected."""
        result = self.analyze(session)
        if not result.is_injection:
            return None
        return Alert(
            timestamp=session.tool_calls[-1].timestamp if session.tool_calls else 0,
            session_id=session.session_id,
            risk_level=RiskLevel.HIGH if result.score > 0.6 else RiskLevel.MEDIUM,
            attack_type=AttackType.A2_PRIV_ESCALATION,
            source_module="InjectionDetector",
            score=result.score,
            explanation=(
                f"Injection pattern detected: indicators={result.indicators}, "
                f"suspicious_sequence={result.suspicious_sequence}"
            ),
        )
