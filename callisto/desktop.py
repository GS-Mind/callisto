"""Local-only desktop dashboard for CALLISTO."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from callisto.collector.models import CallEvent, EventType, Session
from callisto.config import CallistoConfig
from callisto.engine import CallistoEngine
from callisto.security import SecurityError, atomic_write_text, safe_json_dumps, sanitize_value


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "web"
STATE_DIR = Path(os.environ.get("CALLISTO_STATE_DIR", str(Path.home() / ".callisto"))).expanduser()
PROJECTS_FILE = STATE_DIR / "projects.json"
ALERTS_FILE = STATE_DIR / "alerts.json"


def _load_json(path: Path, default: Any) -> Any:
    try:
        if path.exists() and path.stat().st_size <= 8 * 1024 * 1024:
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default
    return default


class DesktopState:
    """In-memory runtime state backed by bounded local JSON files."""

    def __init__(self) -> None:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.engine = CallistoEngine(CallistoConfig())
        self.projects: list[dict[str, Any]] = _load_json(PROJECTS_FILE, [])
        self.alerts: list[dict[str, Any]] = _load_json(ALERTS_FILE, [])
        self.started_at = time.time()

    def save(self) -> None:
        atomic_write_text(PROJECTS_FILE, safe_json_dumps(self.projects))
        atomic_write_text(ALERTS_FILE, safe_json_dumps(self.alerts[-5000:]))


_STATE: DesktopState | None = None


def get_state() -> DesktopState:
    """Create desktop state lazily so imports and --help never write files."""
    global _STATE
    if _STATE is None:
        _STATE = DesktopState()
    return _STATE


class CallistoRequestHandler(BaseHTTPRequestHandler):
    """Small local HTTP handler. It binds to localhost by default."""

    server_version = "CALLISTODesktop/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        data = safe_json_dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if STATIC_DIR.resolve() not in path.resolve().parents and path.resolve() != STATIC_DIR.resolve():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        data = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 2 * 1024 * 1024:
            raise SecurityError("request body too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8") if raw else "{}")
        if not isinstance(data, dict):
            raise SecurityError("request body must be a JSON object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            self._send_file(STATIC_DIR / "index.html")
            return
        if path.startswith("/static/"):
            rel = path.removeprefix("/static/")
            target = (STATIC_DIR / rel).resolve()
            self._send_file(target)
            return
        if path == "/api/status":
            self._send_json({
                "status": "running",
                "version": "1.0.0",
                "uptime_seconds": round(time.time() - get_state().started_at, 1),
                "project_count": len(get_state().projects),
                "alert_count": len(get_state().alerts),
                "circuit_breaker": get_state().engine.breaker.state,
            })
            return
        if path == "/api/projects":
            self._send_json({"projects": get_state().projects})
            return
        if path == "/api/alerts":
            self._send_json({"alerts": get_state().alerts[-200:]})
            return
        if path == "/api/export/report":
            self._send_json({
                "generated_at": time.time(),
                "projects": get_state().projects,
                "alerts": get_state().alerts[-1000:],
                "summary": {
                    "total_alerts": len(get_state().alerts),
                    "critical": sum(1 for a in get_state().alerts if a.get("risk_level") == "CRITICAL"),
                    "high": sum(1 for a in get_state().alerts if a.get("risk_level") == "HIGH"),
                },
            })
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        try:
            data = self._read_json()
            parsed = urlparse(self.path)
            if parsed.path == "/api/projects":
                project = {
                    "id": f"prj_{int(time.time() * 1000)}",
                    "name": str(data.get("name", "本地项目"))[:80],
                    "agent_id": str(data.get("agent_id", "local-agent"))[:80],
                    "mode": str(data.get("mode", "monitor"))[:32],
                    "created_at": time.time(),
                }
                get_state().projects.append(project)
                get_state().save()
                self._send_json({"project": project}, status=201)
                return
            if parsed.path == "/api/analyze":
                session = self._build_session(data)
                alerts = [a.to_safe_dict() for a in get_state().engine.analyze_session(session)]
                get_state().alerts.extend(alerts)
                get_state().save()
                self._send_json({
                    "session_id": session.session_id,
                    "tool_calls": len(session.tool_calls),
                    "alerts": alerts,
                    "blocked": get_state().engine.is_blocked(),
                })
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except (json.JSONDecodeError, SecurityError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": type(exc).__name__}, status=500)

    def _build_session(self, data: dict[str, Any]) -> Session:
        events = data.get("events", [])
        if not isinstance(events, list) or len(events) > 1000:
            raise SecurityError("events must be a list with at most 1000 items")
        session = Session(
            session_id=str(data.get("session_id", f"session_{int(time.time())}"))[:120],
            agent_id=str(data.get("agent_id", "local-agent"))[:120],
        )
        now = time.time()
        for idx, item in enumerate(events):
            if not isinstance(item, dict):
                raise SecurityError(f"event {idx} must be an object")
            event = CallEvent(
                session_id=session.session_id,
                agent_id=session.agent_id,
                timestamp=float(item.get("timestamp", now + idx * 0.01)),
                event_type=EventType.TOOL_CALL,
                tool_name=str(item.get("tool_name", item.get("tool", "")))[:120],
                parameters=sanitize_value(item.get("parameters", item.get("params", {}))),
            )
            session.add_event(event)
        return session


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local CALLISTO desktop dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), CallistoRequestHandler)
    url = f"http://{args.host}:{args.port}/"
    if not args.no_browser:
        webbrowser.open(url)
    print(f"CALLISTO desktop dashboard: {url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCALLISTO desktop dashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
