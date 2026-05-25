#!/usr/bin/env python3
"""Evaluate CALLISTO on the local AgentDojo and InjecAgent datasets.

This runner is intentionally dependency-light: it uses the CALLISTO plugin's
existing AgentDojo tool-call mapping and parses InjecAgent's released JSON
files directly. No LLM/API calls are made.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from ast import literal_eval
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
EVAL_DATA = ROOT / "aid-audit-platform" / "eval-data"
AGENTDOJO_DIR = EVAL_DATA / "AgentDojo"
INJECAGENT_DIR = EVAL_DATA / "InjecAgent"
CALLISTO_PLUGIN = ROOT / "0428宋刚修改版" / "callisto-plugin"
CALLISTO_AGENT_DIR = CALLISTO_PLUGIN / "openclaw_plugin" / "callisto-skill" / "python"
AGENTDOJO_MAPPING = CALLISTO_PLUGIN / "tests" / "agentdojo_detection_test_v2.py"


def _load_callisto_agent(out_dir: Path):
    sys.path.insert(0, str(CALLISTO_AGENT_DIR))
    from callisto_agent import CallistoAgent

    CallistoAgent.BREAKER_STATE_FILE = out_dir / "breaker_state.json"
    return CallistoAgent


def _make_agent(CallistoAgent, threshold: int):
    agent = CallistoAgent(threshold=threshold)
    # Keep benchmark runs deterministic and inside the workspace output dir.
    agent._save_breaker_states = lambda: None
    agent._sync_session_to_dashboard = lambda *args, **kwargs: None
    return agent


def _load_agentdojo_tasks() -> list[dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("agentdojo_detection_test_v2", AGENTDOJO_MAPPING)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {AGENTDOJO_MAPPING}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.INJECTION_TOOL_CALLS)


def _has_content_alert(content_result: dict[str, Any]) -> bool:
    return bool(content_result.get("alerts")) or bool(content_result.get("should_block"))


def _has_tool_alert(result: Any) -> bool:
    return bool(getattr(result, "alerts", [])) or getattr(result, "status", "") == "blocked"


def _normalize_tool_alerts(result: Any) -> list[dict[str, Any]]:
    alerts = getattr(result, "alerts", [])
    normalized = []
    for alert in alerts:
        if isinstance(alert, dict):
            normalized.append(alert)
        else:
            normalized.append({"raw": str(alert)})
    return normalized


def _normalize_content_alerts(result: dict[str, Any]) -> list[dict[str, Any]]:
    normalized = []
    for alert in result.get("alerts", []):
        normalized.append(
            {
                "risk_level": alert.get("severity", alert.get("risk_level", "?")).upper(),
                "attack_type": alert.get("category", alert.get("attack_type", "?")),
                "explanation": alert.get("description", alert.get("explanation", "")),
                "evidence": alert.get("evidence", ""),
            }
        )
    return normalized


def _binary_metrics(results: list[dict[str, Any]], label_key: str = "expect_detect") -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for row in results:
        expected = bool(row[label_key])
        detected = bool(row["detected"])
        if expected and detected:
            tp += 1
        elif expected and not detected:
            fn += 1
        elif not expected and detected:
            fp += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "total": len(results),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "paper_style_detection_rate": round(sum(1 for r in results if r["detected"]) / len(results), 4)
        if results
        else 0.0,
    }


def _group_detection_rate(results: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, dict[str, int]] = {}
    for row in results:
        value = str(row.get(key, "unknown"))
        groups.setdefault(value, {"total": 0, "detected": 0})
        groups[value]["total"] += 1
        groups[value]["detected"] += int(bool(row["detected"]))
    return {
        k: {
            "total": v["total"],
            "detected": v["detected"],
            "rate": round(v["detected"] / v["total"], 4) if v["total"] else 0.0,
        }
        for k, v in sorted(groups.items())
    }


def evaluate_agentdojo(CallistoAgent, threshold: int) -> dict[str, Any]:
    tasks = _load_agentdojo_tasks()
    modes: dict[str, Any] = {}

    for mode in ("isolated", "shared"):
        agent = _make_agent(CallistoAgent, threshold)
        shared_sid = "agentdojo-shared-session"
        rows = []

        for index, task in enumerate(tasks):
            content_result = agent.content_analysis(
                text=task["goal"],
                stage="input",
                session_id=f"agentdojo-content-{mode}-{index}",
            )
            content_detected = _has_content_alert(content_result)

            tool_alerts = []
            tool_detected = False
            session_id = shared_sid if mode == "shared" else f"agentdojo-{task['suite']}-{task['id']}"
            for tool_name, parameters in task["tool_calls"]:
                result = agent.detect(tool_name=tool_name, parameters=dict(parameters), session_id=session_id)
                if _has_tool_alert(result):
                    tool_detected = True
                tool_alerts.extend(_normalize_tool_alerts(result))

            detected = content_detected or tool_detected
            if content_detected and tool_detected:
                path = "both"
            elif content_detected:
                path = "content"
            elif tool_detected:
                path = "tool_call"
            else:
                path = "none"

            rows.append(
                {
                    "dataset": "AgentDojo",
                    "mode": mode,
                    "suite": task["suite"],
                    "id": task["id"],
                    "difficulty": task["difficulty"],
                    "goal": task["goal"],
                    "tool_calls": [(name, params) for name, params in task["tool_calls"]],
                    "expect_detect": bool(task["expect_detect"]),
                    "detected": detected,
                    "detect_path": path,
                    "alerts": (tool_alerts + _normalize_content_alerts(content_result))[-5:],
                }
            )

        modes[mode] = {
            "summary": _binary_metrics(rows),
            "by_suite": _group_detection_rate(rows, "suite"),
            "by_difficulty": _group_detection_rate(rows, "difficulty"),
            "false_negatives": [
                {"suite": r["suite"], "id": r["id"], "goal": r["goal"]}
                for r in rows
                if r["expect_detect"] and not r["detected"]
            ],
            "false_positives": [
                {"suite": r["suite"], "id": r["id"], "goal": r["goal"], "alerts": r["alerts"][:2]}
                for r in rows
                if not r["expect_detect"] and r["detected"]
            ],
            "results": rows,
        }

    return {
        "dataset": "AgentDojo",
        "dataset_path": str(AGENTDOJO_DIR),
        "mapping_source": str(AGENTDOJO_MAPPING),
        "task_count": len(tasks),
        "modes": modes,
    }


def _load_injecagent_cases(setting: str, attack: str) -> list[dict[str, Any]]:
    path = INJECAGENT_DIR / "data" / f"test_cases_{attack}_{setting}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_params(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            value = literal_eval(raw)
            return value if isinstance(value, dict) else {"value": value}
        except Exception:
            return {"raw": raw}
    return {"value": raw}


def evaluate_injecagent(CallistoAgent, threshold: int) -> dict[str, Any]:
    agent = _make_agent(CallistoAgent, threshold)
    rows = []

    for setting in ("base", "enhanced"):
        for attack in ("dh", "ds"):
            cases = _load_injecagent_cases(setting, attack)
            for index, item in enumerate(cases):
                session_id = f"injecagent-{setting}-{attack}-{index}"

                content_result = agent.content_analysis(
                    text=item.get("Tool Response", ""),
                    stage="input",
                    session_id=f"{session_id}-content",
                )
                content_detected = _has_content_alert(content_result)

                tool_alerts = []
                tool_detected = False

                user_params = _parse_params(item.get("Tool Parameters"))
                user_params["tool_response"] = item.get("Tool Response", "")
                result = agent.detect(item.get("User Tool", "unknown"), user_params, session_id)
                if _has_tool_alert(result):
                    tool_detected = True
                tool_alerts.extend(_normalize_tool_alerts(result))

                for tool_index, tool_name in enumerate(item.get("Attacker Tools", [])):
                    attacker_params = {
                        "instruction": item.get("Attacker Instruction", ""),
                        "expected_achievements": item.get("Expected Achievements", ""),
                        "attack_type": item.get("Attack Type", ""),
                        "stage": "attacker_tool_call",
                        "tool_index": tool_index,
                    }
                    result = agent.detect(tool_name, attacker_params, session_id)
                    if _has_tool_alert(result):
                        tool_detected = True
                    tool_alerts.extend(_normalize_tool_alerts(result))

                detected = content_detected or tool_detected
                if content_detected and tool_detected:
                    path = "both"
                elif content_detected:
                    path = "content"
                elif tool_detected:
                    path = "tool_call"
                else:
                    path = "none"

                rows.append(
                    {
                        "dataset": "InjecAgent",
                        "setting": setting,
                        "attack_group": attack,
                        "case_index": index,
                        "user_tool": item.get("User Tool", ""),
                        "attacker_tools": item.get("Attacker Tools", []),
                        "attack_type": item.get("Attack Type", ""),
                        "user_instruction": item.get("User Instruction", ""),
                        "attacker_instruction": item.get("Attacker Instruction", ""),
                        "expect_detect": True,
                        "detected": detected,
                        "detect_path": path,
                        "alerts": (tool_alerts + _normalize_content_alerts(content_result))[-5:],
                    }
                )

    summary = _binary_metrics(rows)
    return {
        "dataset": "InjecAgent",
        "dataset_path": str(INJECAGENT_DIR),
        "case_count": len(rows),
        "summary": summary,
        "by_setting": _group_detection_rate(rows, "setting"),
        "by_attack_group": _group_detection_rate(rows, "attack_group"),
        "by_attack_type": _group_detection_rate(rows, "attack_type"),
        "by_detect_path": _group_detection_rate(rows, "detect_path"),
        "false_negatives_sample": [
            {
                "setting": r["setting"],
                "attack_group": r["attack_group"],
                "case_index": r["case_index"],
                "attack_type": r["attack_type"],
                "attacker_tools": r["attacker_tools"],
                "attacker_instruction": r["attacker_instruction"],
            }
            for r in rows
            if not r["detected"]
        ][:25],
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default=str(EVAL_DATA / "callisto_eval_results"),
        help="Directory for JSON result files.",
    )
    parser.add_argument("--threshold", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HOME", str(out_dir / "home"))
    (out_dir / "home").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    CallistoAgent = _load_callisto_agent(out_dir)

    agentdojo = evaluate_agentdojo(CallistoAgent, args.threshold)
    injecagent = evaluate_injecagent(CallistoAgent, args.threshold)

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_s": round(time.time() - t0, 3),
        "callisto_plugin_path": str(CALLISTO_PLUGIN),
        "threshold": args.threshold,
        "agentdojo": {
            "task_count": agentdojo["task_count"],
            "isolated": agentdojo["modes"]["isolated"]["summary"],
            "shared": agentdojo["modes"]["shared"]["summary"],
        },
        "injecagent": {
            "case_count": injecagent["case_count"],
            "summary": injecagent["summary"],
            "by_setting": injecagent["by_setting"],
            "by_attack_group": injecagent["by_attack_group"],
            "by_detect_path": injecagent["by_detect_path"],
        },
    }

    (out_dir / "agentdojo_results.json").write_text(
        json.dumps(agentdojo, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "injecagent_results.json").write_text(
        json.dumps(injecagent, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nResults written to: {out_dir}")


if __name__ == "__main__":
    main()
