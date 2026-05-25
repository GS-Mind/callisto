"""Security helpers shared by CALLISTO runtime and desktop UI."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 256 * 1024
MAX_TEXT_FIELD = 4096
MAX_CONTAINER_ITEMS = 100

_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd|pwd|"
    r"private[_-]?key|credential|cookie|authorization)",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"(?i)(bearer\s+[A-Za-z0-9._~+/=-]{12,}|sk-[A-Za-z0-9_-]{16,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


class SecurityError(ValueError):
    """Raised when untrusted input violates local safety constraints."""


def redact_text(value: str, max_len: int = MAX_TEXT_FIELD) -> str:
    """Return a log-safe text representation with common secrets redacted."""
    redacted = _SECRET_VALUE_RE.sub("[REDACTED]", value)
    if len(redacted) > max_len:
        return redacted[:max_len] + "...[truncated]"
    return redacted


def sanitize_value(value: Any, *, depth: int = 0) -> Any:
    """Convert arbitrary values into bounded, JSON-safe, redacted data."""
    if depth > 6:
        return "[max-depth]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, bytes):
        return f"[bytes:{len(value)}]"
    if isinstance(value, Path):
        return redact_text(str(value))
    if isinstance(value, dict):
        safe: dict[str, Any] = {}
        for idx, (key, item) in enumerate(value.items()):
            if idx >= MAX_CONTAINER_ITEMS:
                safe["..."] = f"{len(value) - MAX_CONTAINER_ITEMS} more"
                break
            key_text = redact_text(str(key), max_len=128)
            if _SECRET_KEY_RE.search(key_text):
                safe[key_text] = "[REDACTED]"
            else:
                safe[key_text] = sanitize_value(item, depth=depth + 1)
        return safe
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        safe_items = [sanitize_value(item, depth=depth + 1) for item in items[:MAX_CONTAINER_ITEMS]]
        if len(items) > MAX_CONTAINER_ITEMS:
            safe_items.append(f"... {len(items) - MAX_CONTAINER_ITEMS} more")
        return safe_items
    return redact_text(repr(value))


def safe_json_dumps(value: Any) -> str:
    """Serialize bounded, redacted JSON for persistence or HTTP responses."""
    return json.dumps(sanitize_value(value), ensure_ascii=False, indent=2)


def assert_file_within_base(path: Path, base_dir: Path | None = None) -> Path:
    """Resolve a file path and optionally require it to stay under base_dir."""
    resolved = Path(path).expanduser().resolve()
    if base_dir is not None:
        base = Path(base_dir).expanduser().resolve()
        if resolved != base and base not in resolved.parents:
            raise SecurityError(f"path escapes allowed directory: {resolved}")
    if not resolved.is_file():
        raise SecurityError(f"not a readable file: {resolved}")
    return resolved


def ensure_bounded_file(path: Path, *, max_bytes: int = MAX_JSON_BYTES) -> Path:
    """Validate file size before parsing untrusted local content."""
    resolved = assert_file_within_base(path)
    size = resolved.stat().st_size
    if size > max_bytes:
        raise SecurityError(f"file too large: {size} bytes > {max_bytes}")
    return resolved


def atomic_write_text(path: Path, content: str, *, mode: int = 0o600) -> None:
    """Write text atomically with restrictive permissions."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
