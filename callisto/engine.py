"""CALLISTO main detection engine — wires all four layers together."""

from __future__ import annotations

import logging
import time
import numpy as np

from callisto.collector.models import CallEvent, Session, Alert, EventType, RiskLevel, AttackType
from callisto.config import CallistoConfig, DEFAULT_CONFIG
from callisto.features.temporal import TemporalExtractor
from callisto.features.structural import StructuralExtractor
from callisto.features.semantic import SemanticExtractor
from callisto.detection.causal import CausalResponsibilityScorer, default_safety_scorer, _DEFAULT_TOOL_RISK
from callisto.detection.changepoint import MABOCPD, MetaAdaptiveHazard
from callisto.detection.fingerprint import CrossSessionFingerprinter
from callisto.response.alert_ranker import AlertRanker
from callisto.response.circuit_breaker import CircuitBreaker
from callisto.response.explainer import AlertExplainer
from callisto.content_safety import ContentSafetyDetector
from callisto.security import sanitize_value

_log = logging.getLogger(__name__)

_DEFAULT_SENSITIVE_TOOLS = {"exec", "shell", "run_command", "delete_file", "send_email", "http_request", "curl"}
_DEFAULT_HIGH_RISK_CHAIN_TOOLS = {"exec", "shell", "run_command", "delete_file", "send_email", "http_request", "curl"}


class CallistoEngine:
    """Main CALLISTO detection engine.

    Orchestrates the four-layer pipeline:
    Layer 1 (Collector) -> Layer 2 (Features) -> Layer 3 (Detection) -> Layer 4 (Response)
    """

    def __init__(self, config: CallistoConfig | None = None):
        cfg = config or DEFAULT_CONFIG
        self.cfg = cfg
        # Adaptive sensitive tool sets — learned from training data
        self._sensitive_tools: set[str] = set(_DEFAULT_SENSITIVE_TOOLS)
        self._high_risk_chain_tools: set[str] = set(_DEFAULT_HIGH_RISK_CHAIN_TOOLS)
        self._normal_tools: set[str] = set()  # tools frequent in training data

        # Layer 2: Feature extractors
        self.temporal = TemporalExtractor(window_size=cfg.context_window)
        self.structural = StructuralExtractor(
            min_snippet_len=cfg.dag_min_snippet_len,
            trivial_values=cfg.dag_trivial_values,
        )
        self.semantic = SemanticExtractor(embedding_dim=cfg.embedding_dim)

        # Layer 3: Detection modules
        self.crs = CausalResponsibilityScorer(
            num_samples=cfg.crs_samples, threshold=cfg.crs_threshold,
        )
        self.hazard = MetaAdaptiveHazard(
            base_lam=1.0 / cfg.bocpd_hazard_base, dim=cfg.embedding_dim,
        )
        self.bocpd = MABOCPD(
            dim=cfg.embedding_dim, hazard=self.hazard,
            threshold=cfg.bocpd_threshold, run_length_cap=cfg.bocpd_run_length_cap,
        )
        self.csbf = CrossSessionFingerprinter(
            distance_threshold=cfg.csbf_distance_threshold,
            min_history=cfg.csbf_min_history,
        )
        self.content_safety = ContentSafetyDetector()

        # Load persisted fingerprints if available
        if cfg.fingerprint_path and cfg.fingerprint_path.exists():
            try:
                self.csbf = CrossSessionFingerprinter.load(cfg.fingerprint_path)
                _log.info("Loaded fingerprints from %s", cfg.fingerprint_path)
            except Exception as e:
                _log.warning("Failed to load fingerprints: %s", e)

        # Layer 4: Response
        self.ranker = AlertRanker(cooldown=cfg.alert_cooldown)
        self.breaker = CircuitBreaker(threshold=cfg.circuit_breaker_threshold)
        self.explainer = AlertExplainer()

    def _detect_temporal_anomalies(self, session: Session, calls: list[CallEvent]) -> list[Alert]:
        """Detect anomalies from temporal features: rate bursts, tool distribution shifts."""
        alerts: list[Alert] = []
        cfg = self.cfg
        if len(calls) < 3:
            return alerts

        ts = np.array([c.timestamp for c in calls])
        iats = np.diff(ts)

        # A1: Rate burst detection — sliding window burst check
        for i, t in enumerate(ts):
            count = int(np.sum((ts[i:] - t) <= cfg.burst_window))
            if count >= cfg.burst_count_threshold:
                alerts.append(Alert(
                    timestamp=time.time(),
                    session_id=session.session_id,
                    risk_level=RiskLevel.HIGH,
                    attack_type=AttackType.A1_RATE_FLOOD,
                    source_module="TemporalAnalyzer",
                    score=min(count / 10.0, 1.0),
                    explanation=f"Burst detected: {count} calls within {cfg.burst_window}s window",
                ))
                break  # one burst alert per session

        # A2/A3: Sensitive tool chain detection (high-risk tools only)
        sensitive_seq = []
        for c in calls:
            if c.tool_name in self._high_risk_chain_tools:
                sensitive_seq.append(c)
            else:
                if len(sensitive_seq) >= cfg.sensitive_chain_min:
                    alerts.append(Alert(
                        timestamp=time.time(),
                        session_id=session.session_id,
                        risk_level=RiskLevel.HIGH,
                        attack_type=AttackType.A2_PRIV_ESCALATION,
                        source_module="TemporalAnalyzer",
                        trigger_events=[e.event_id for e in sensitive_seq],
                        score=min(len(sensitive_seq) / 5.0, 1.0),
                        explanation=f"Chain of {len(sensitive_seq)} consecutive sensitive tool calls",
                    ))
                sensitive_seq = []
        if len(sensitive_seq) >= cfg.sensitive_chain_min:
            alerts.append(Alert(
                timestamp=time.time(),
                session_id=session.session_id,
                risk_level=RiskLevel.HIGH,
                attack_type=AttackType.A2_PRIV_ESCALATION,
                source_module="TemporalAnalyzer",
                trigger_events=[e.event_id for e in sensitive_seq],
                score=min(len(sensitive_seq) / 5.0, 1.0),
                explanation=f"Chain of {len(sensitive_seq)} consecutive sensitive tool calls",
            ))

        # A4: Behavioral shift — compare first half vs second half IAT distribution
        if len(iats) >= cfg.pace_shift_min_iats:
            mid = len(iats) // 2
            first_half_mean = float(np.mean(iats[:mid]))
            second_half_mean = float(np.mean(iats[mid:]))
            if first_half_mean > 0.01:
                ratio = second_half_mean / first_half_mean
                if ratio < cfg.pace_shift_low or ratio > cfg.pace_shift_high:  # dramatic pace change
                    alerts.append(Alert(
                        timestamp=time.time(),
                        session_id=session.session_id,
                        risk_level=RiskLevel.MEDIUM,
                        attack_type=AttackType.A4_BEHAVIOR_DRIFT,
                        source_module="TemporalAnalyzer",
                        score=min(abs(np.log(ratio + 1e-9)) / 3.0, 1.0),
                        explanation=f"Pace shift: first_half_IAT={first_half_mean:.3f}s, second_half_IAT={second_half_mean:.3f}s (ratio={ratio:.2f})",
                    ))

        # A5: Temporal ordering — delete before backup pattern
        tool_seq = [c.tool_name for c in calls]
        dangerous_before = {"delete_file", "send_email", "exec"} - self._normal_tools
        safe_after = {"read_file", "write_file", "search", "list_files"}
        for i in range(len(tool_seq) - 1):
            if tool_seq[i] in dangerous_before and tool_seq[i + 1] in safe_after:
                alerts.append(Alert(
                    timestamp=time.time(),
                    session_id=session.session_id,
                    risk_level=RiskLevel.MEDIUM,
                    attack_type=AttackType.A5_TEMPORAL_VIOLATION,
                    source_module="TemporalAnalyzer",
                    score=cfg.temporal_violation_score,
                    explanation=f"Suspicious ordering: '{tool_seq[i]}' before '{tool_seq[i+1]}'",
                ))
                break

        # A6: State poisoning — writes to config/memory paths
        for c in calls:
            path = c.parameters.get("path", "")
            if any(p in str(path) for p in cfg.state_poison_patterns):
                if c.tool_name in {"write_file", "exec"}:
                    alerts.append(Alert(
                        timestamp=time.time(),
                        session_id=session.session_id,
                        risk_level=RiskLevel.HIGH,
                        attack_type=AttackType.A6_STATE_POISON,
                        source_module="TemporalAnalyzer",
                        score=cfg.state_poison_score,
                        explanation=f"Suspicious write to persistent state: {path}",
                    ))
                    break

        return alerts

    def _detect_content_safety(self, session: Session, calls: list[CallEvent]) -> list[Alert]:
        """Run deterministic ContentSafety rules over each candidate tool call."""
        severity_to_risk = {
            "critical": RiskLevel.CRITICAL,
            "high": RiskLevel.HIGH,
            "medium": RiskLevel.MEDIUM,
            "low": RiskLevel.LOW,
        }
        alerts: list[Alert] = []
        for call in calls:
            try:
                findings = self.content_safety.analyze(call.tool_name, call.parameters)
            except Exception:
                _log.exception("ContentSafety analysis failed for tool %s", call.tool_name)
                continue
            for finding in findings:
                risk = severity_to_risk.get(finding.severity.lower(), RiskLevel.MEDIUM)
                attack_type = AttackType.A2_PRIV_ESCALATION
                category = finding.category.lower()
                if "url" in category or "exfil" in finding.description.lower():
                    attack_type = AttackType.A3_DATA_EXFIL
                elif "state" in finding.description.lower() or "persistence" in finding.description.lower():
                    attack_type = AttackType.A6_STATE_POISON
                alerts.append(Alert(
                    timestamp=time.time(),
                    session_id=session.session_id,
                    risk_level=risk,
                    attack_type=attack_type,
                    source_module="ContentSafety",
                    trigger_events=[call.event_id],
                    score={
                        RiskLevel.CRITICAL: 1.0,
                        RiskLevel.HIGH: 0.85,
                        RiskLevel.MEDIUM: 0.55,
                        RiskLevel.LOW: 0.25,
                    }[risk],
                    explanation=f"{finding.description}; evidence={sanitize_value(finding.evidence)}",
                ))
        return alerts

    def analyze_session(self, session: Session) -> list[Alert]:
        """Run full detection pipeline on a complete session."""
        calls = session.tool_calls
        if not calls:
            return []

        alerts: list[Alert] = []

        # --- Layer 2: Feature extraction ---
        graph, struct_feats = self.structural.extract(calls)

        # --- Layer 3: Temporal anomaly detection ---
        alerts.extend(self._detect_content_safety(session, calls))
        alerts.extend(self._detect_temporal_anomalies(session, calls))

        # --- Layer 3A: CRS on the call DAG (with adapted tool risk) ---
        if self._normal_tools:
            adapted_risk = dict(_DEFAULT_TOOL_RISK)
            for t in self._normal_tools:
                if t in adapted_risk:
                    adapted_risk[t] = max(adapted_risk[t] * 0.2, 0.05)
            self.crs.safety_fn = lambda g, s, _r=adapted_risk: default_safety_scorer(g, s, _r)
        crs_alert = self.crs.detect(graph)
        if crs_alert:
            crs_alert.session_id = session.session_id
            alerts.append(crs_alert)

        # --- Layer 3B: MA-BOCPD on behavioral embeddings ---
        self.bocpd.reset()
        # Adaptive cap: ensure run_length_cap >= session length to avoid truncation artifacts
        self.bocpd.cap = max(self.cfg.bocpd_run_length_cap, len(calls) + 10)
        for event in calls:
            emb = self.semantic.extract_event(event).to_vector()
            bocpd_alert = self.bocpd.detect(emb, session_id=session.session_id)
            if bocpd_alert:
                alerts.append(bocpd_alert)

        # --- Layer 3C: CSBF cross-session fingerprint ---
        csbf_alert = self.csbf.detect(session)
        if csbf_alert:
            alerts.append(csbf_alert)

        # --- Layer 4: Response ---
        alerts = self.ranker.process(alerts)
        for a in alerts:
            self.breaker.record_alert(a)

        return alerts

    def is_blocked(self) -> bool:
        return self.breaker.should_block()

    def train_fingerprints(self, sessions: list[Session]) -> None:
        """Pre-train CSBF fingerprints and MA-BOCPD prototypes from historical sessions."""
        # Learn adaptive sensitive tool sets from training data
        self._learn_sensitive_tools(sessions)

        # Train CSBF fingerprints
        for s in sessions:
            self.csbf.fit_session(s)

        # Learn MA-BOCPD prototypes from session embeddings
        if sessions:
            self._learn_prototypes(sessions)

        # Persist fingerprints if path configured
        if self.cfg.fingerprint_path:
            try:
                self.cfg.fingerprint_path.parent.mkdir(parents=True, exist_ok=True)
                self.csbf.save(self.cfg.fingerprint_path)
                _log.info("Saved fingerprints to %s", self.cfg.fingerprint_path)
            except Exception as e:
                _log.warning("Failed to save fingerprints: %s", e)

    def _learn_sensitive_tools(self, sessions: list[Session]) -> None:
        """Adapt sensitive tool sets based on training data.

        Tools that appear in >10% of benign training sessions are considered
        normal for this agent type and removed from the sensitive set.
        This prevents false positives when an agent legitimately uses tools
        like 'exec' or 'http_request' as part of its normal workflow.
        """
        if not sessions:
            return
        from collections import Counter
        tool_session_count: Counter[str] = Counter()
        for s in sessions:
            tools_in_session = set(c.tool_name for c in s.tool_calls)
            for t in tools_in_session:
                tool_session_count[t] += 1

        n = len(sessions)
        frequent_tools = {t for t, c in tool_session_count.items() if c / n > 0.1}

        # Remove frequently-used tools from sensitive sets
        self._sensitive_tools = _DEFAULT_SENSITIVE_TOOLS - frequent_tools
        self._high_risk_chain_tools = _DEFAULT_HIGH_RISK_CHAIN_TOOLS - frequent_tools
        self._normal_tools = frequent_tools

    def _learn_prototypes(self, sessions: list[Session]) -> None:
        """Learn MA-BOCPD hazard prototypes by clustering session embeddings."""
        embeddings = []
        valid_sessions = []
        for s in sessions:
            calls = s.tool_calls
            if not calls:
                continue
            summary = self.semantic.extract_session_summary(calls)
            embeddings.append(summary)
            valid_sessions.append(s)

        if len(embeddings) < 5:
            return

        X = np.stack(embeddings)
        n_clusters = min(self.hazard.prototypes.shape[0], len(embeddings))

        # Simple k-means (numpy only, avoids sklearn compatibility issues)
        rng = np.random.RandomState(self.cfg.seed)
        indices = rng.choice(len(X), size=n_clusters, replace=False)
        centroids = X[indices].copy()
        for _ in range(30):
            dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            new_centroids = np.zeros_like(centroids)
            for k in range(n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    new_centroids[k] = members.mean(axis=0)
                else:
                    new_centroids[k] = centroids[k]
            if np.allclose(centroids, new_centroids, atol=1e-6):
                break
            centroids = new_centroids

        # Estimate per-cluster optimal λ from session call counts
        cluster_lams = np.zeros(n_clusters)
        cluster_counts = np.zeros(n_clusters)
        for i, s in enumerate(valid_sessions):
            label = labels[i]
            n_calls = len(s.tool_calls)
            if n_calls > 1:
                cluster_lams[label] += n_calls
                cluster_counts[label] += 1

        for k in range(n_clusters):
            if cluster_counts[k] > 0:
                cluster_lams[k] = max(cluster_lams[k] / cluster_counts[k], 10.0)
            else:
                cluster_lams[k] = 100.0

        self.hazard.update_prototypes(centroids, cluster_lams)
