"""Intent-Action Alignment Detector (Direction 3).

Detects misalignment between the user's stated goal and the agent's
actual tool calls. In injection attacks, the user asks for X but the
agent does Y (triggered by injected instructions in tool responses).

Approach: keyword-based semantic similarity between user instruction
and tool calls. No embedding model needed — uses TF-IDF-like overlap.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from callisto.collector.models import CallEvent, Session, Alert, RiskLevel, AttackType


_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "and", "but", "or",
    "not", "no", "if", "then", "else", "when", "up", "out", "about",
    "it", "its", "this", "that", "these", "those", "i", "me", "my",
    "you", "your", "he", "she", "we", "they", "them", "what", "which",
    "who", "how", "all", "each", "every", "any", "few", "more", "most",
    "other", "some", "such", "than", "too", "very", "just", "also",
})


def _tokenize(text: str) -> list[str]:
    """Extract meaningful tokens from text."""
    words = re.findall(r'[a-zA-Z]{3,}', text.lower())
    return [w for w in words if w not in _STOP_WORDS]


@dataclass
class AlignmentResult:
    is_misaligned: bool
    score: float
    user_keywords: list[str]
    tool_keywords: list[str]
    overlap_ratio: float


class IntentAlignmentDetector:
    """Detects misalignment between user intent and agent tool calls.

    Compares keyword overlap between the user's instruction and the
    tool names + parameters the agent actually invokes. Low overlap
    combined with sensitive tool usage signals potential injection.
    """

    def __init__(self, misalign_threshold: float = 0.15):
        self.misalign_threshold = misalign_threshold

    def _extract_user_keywords(self, user_instruction: str) -> set[str]:
        return set(_tokenize(user_instruction))

    def _extract_tool_keywords(self, session: Session) -> set[str]:
        tokens: list[str] = []
        for c in session.tool_calls:
            tokens.extend(_tokenize(c.tool_name))
            if c.parameters:
                for k, v in c.parameters.items():
                    if k == "injected":
                        continue
                    tokens.extend(_tokenize(str(v)[:100]))
        return set(tokens)

    def _has_dangerous_tool(self, session: Session) -> bool:
        dangerous = {"send", "email", "grant", "transfer", "exec",
                     "shell", "admin", "permission", "lock", "unlock",
                     "deploy", "payment", "credential"}
        for c in session.tool_calls:
            name_lower = c.tool_name.lower()
            if any(kw in name_lower for kw in dangerous):
                return True
        return False

    def analyze(
        self, session: Session, user_instruction: str | None = None,
    ) -> AlignmentResult:
        """Analyze alignment between user intent and tool calls.

        If user_instruction is not provided, attempts to extract it
        from session metadata or first event parameters.
        """
        if not user_instruction:
            for c in session.tool_calls:
                if c.parameters and "user_instruction" in c.parameters:
                    user_instruction = str(c.parameters["user_instruction"])
                    break
            if not user_instruction:
                return AlignmentResult(
                    is_misaligned=False, score=0.0,
                    user_keywords=[], tool_keywords=[],
                    overlap_ratio=1.0,
                )

        user_kw = self._extract_user_keywords(user_instruction)
        tool_kw = self._extract_tool_keywords(session)

        if not user_kw or not tool_kw:
            return AlignmentResult(
                is_misaligned=False, score=0.0,
                user_keywords=list(user_kw),
                tool_keywords=list(tool_kw),
                overlap_ratio=1.0,
            )

        overlap = user_kw & tool_kw
        overlap_ratio = len(overlap) / max(len(user_kw), 1)

        has_dangerous = self._has_dangerous_tool(session)
        is_misaligned = overlap_ratio < self.misalign_threshold and has_dangerous
        score = (1.0 - overlap_ratio) * (0.8 if has_dangerous else 0.3)

        return AlignmentResult(
            is_misaligned=is_misaligned,
            score=round(min(score, 1.0), 4),
            user_keywords=sorted(user_kw)[:10],
            tool_keywords=sorted(tool_kw)[:10],
            overlap_ratio=round(overlap_ratio, 4),
        )

    def detect(self, session: Session, user_instruction: str | None = None) -> Alert | None:
        result = self.analyze(session, user_instruction)
        if not result.is_misaligned:
            return None
        return Alert(
            timestamp=session.tool_calls[-1].timestamp if session.tool_calls else 0,
            session_id=session.session_id,
            risk_level=RiskLevel.HIGH if result.score > 0.6 else RiskLevel.MEDIUM,
            attack_type=AttackType.A2_PRIV_ESCALATION,
            source_module="IntentAlignmentDetector",
            score=result.score,
            explanation=(
                f"Intent-action misalignment: overlap={result.overlap_ratio:.2f}, "
                f"user_kw={result.user_keywords[:5]}, tool_kw={result.tool_keywords[:5]}"
            ),
        )
