"""OpenClaw JSONL session log parser.

Parses OpenClaw's JSONL log format into CALLISTO CallEvent streams.
Supports both file-based batch parsing and real-time watching.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Generator

from callisto.collector.models import CallEvent, EventType, Session
from callisto.security import MAX_JSONL_LINE_BYTES, SecurityError, ensure_bounded_file, sanitize_value

_log = logging.getLogger(__name__)

def parse_event(raw: dict) -> CallEvent | None:
    """Parse a single JSONL record into a CallEvent."""
    etype_str = raw.get("type", "")
    try:
        etype = EventType(etype_str)
    except ValueError:
        etype = EventType.CUSTOM

    if etype not in (EventType.TOOL_CALL, EventType.TOOL_RESULT):
        return None

    timestamp = raw.get("timestamp", time.time())
    try:
        timestamp = float(timestamp)
    except (TypeError, ValueError):
        timestamp = time.time()

    params = raw.get("parameters", raw.get("params", {}))
    if not isinstance(params, dict):
        params = {"value": params}

    return CallEvent(
        event_id=raw.get("id", ""),
        session_id=raw.get("sessionId", ""),
        agent_id=raw.get("agentId", ""),
        timestamp=timestamp,
        event_type=etype,
        tool_name=raw.get("toolName", raw.get("tool", "")),
        parameters=sanitize_value(params),
        result=sanitize_value(raw.get("result")),
        duration_ms=raw.get("durationMs", 0.0),
    )


def parse_session_file(path: Path) -> Session:
    """Parse an entire JSONL session file into a Session object."""
    path = ensure_bounded_file(path)
    session = Session(session_id=path.stem)
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if len(line.encode("utf-8", errors="ignore")) > MAX_JSONL_LINE_BYTES:
                raise SecurityError(f"JSONL line {line_no} exceeds size limit")
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                _log.warning("Skipping malformed JSONL line %d in %s", line_no, path)
                continue
            if not isinstance(raw, dict):
                _log.warning("Skipping non-object JSONL line %d in %s", line_no, path)
                continue
            event = parse_event(raw)
            if event:
                session.add_event(event)
    return session
