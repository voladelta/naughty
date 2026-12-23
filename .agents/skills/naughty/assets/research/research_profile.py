"""Versioned research contract, evidence summaries, routing diagnostics, and fixtures."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import polars as pl

try:
    from compare import trial_metric as _compare_trial_metric
except ImportError:
    _compare_trial_metric = None

PROFILES = ("bar_returns.v1",)
ROUTING_FLAGS = (
    "possible_duplicate",
    "parameter_only",
    "missing_control",
    "confounded_exposure",
    "unclear_execution",
    "incomplete_provenance",
    "low_independent_sample",
    "ok",
)
LEGACY_CONTRACT = {
    "version": 1,
    "profile": "bar_returns.v1",
    "claim": "net_performance",
    "observation_unit": "portfolio_mark",
    "independence_unit": "time_block",
    "benchmark": "T000",
    "screen_budget": 0,
}


def _nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def resolve_research_contract(manifest: dict) -> dict:
    """Resolve the explicit versioned research contract or legacy defaults."""
    if not isinstance(manifest, dict):
        raise TypeError("Manifest must be a JSON object")
    if "research" not in manifest:
        return dict(LEGACY_CONTRACT)
    research = manifest["research"]
    if not isinstance(research, dict):
        raise TypeError("Manifest research contract must be an object")
    version = research.get("version")
    if type(version) is not int or version != 2:
        raise ValueError("Research contract version must be 2")
    profile = research.get("profile")
    if profile not in PROFILES:
        raise ValueError(f"Unsupported research profile: {profile!r}")
    for key in ("claim", "observation_unit", "independence_unit", "benchmark"):
        if not _nonempty_string(research.get(key)):
            raise ValueError(f"Research contract requires a non-empty string {key}")
    budget = research.get("screen_budget")
    if type(budget) is not int or budget < 0:
        raise ValueError("Research contract screen_budget must be a non-negative integer")
    if profile == "bar_returns.v1" and not _nonempty_string(manifest.get("venue")):
        raise ValueError("bar_returns.v1 requires an explicit non-empty venue")
    return {
        "version": version,
        "profile": profile,
        "claim": research["claim"],
        "observation_unit": research["observation_unit"],
        "independence_unit": research["independence_unit"],
        "benchmark": research["benchmark"],
        "screen_budget": budget,
    }


def _parse_json(value: object, default):
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return default
    return default


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _trial_meta(record: dict, trial: tuple[dict, pl.DataFrame] | None) -> dict:
    if trial is not None:
        return trial[0] if isinstance(trial[0], dict) else {}
    path = record.get("evidence")
    if _nonempty_string(path):
        result = Path(path) / "result.json"
        if result.is_file():
            try:
                meta = json.loads(result.read_text())
            except (OSError, json.JSONDecodeError):
                return {}
            return meta if isinstance(meta, dict) else {}
    return {}


def _signal_check_status(record: dict, meta: dict) -> tuple[str, list[str]]:
    check = record.get("signal_check")
    if not isinstance(check, dict):
        check = meta.get("signal_check") if isinstance(meta.get("signal_check"), dict) else None
    evidence: list[str] = []
    if not check:
        return "pending", ["No signal replay evidence recorded"]
    status = check.get("status")
    evidence.append(f"signal_check.status={status}")
    if status in ("matched", "attested"):
        return "passed", evidence
    if status == "failed":
        if check.get("reason"):
            evidence.append(str(check["reason"]))
        return "failed", evidence
    if status == "manual":
        reviews = record.get("reviews", {}) if isinstance(record.get("reviews"), dict) else {}
        review = reviews.get("signals", {}) if isinstance(reviews.get("signals"), dict) else {}
        verdict = review.get("verdict")
        evidence.append(f"signals_review={verdict}")
        if verdict == "accept":
            return "passed", evidence
        if verdict == "reject":
            return "failed", evidence
        return "pending", evidence
    if status in (None, "pending", "unknown"):
        return "pending", evidence
    return "inconclusive", evidence


def _control_check(record: dict, report: dict) -> tuple[str, list[str]]:
    falsification = report.get("falsification") if isinstance(report, dict) else None
    if not isinstance(falsification, dict) or not falsification:
        if record.get("decision") == "baseline" or record.get("kind") == "baseline":
            return "not_applicable", ["Baseline trial has no explicit control comparison"]
        return "pending", ["No recorded falsification against a control"]
    outcome = falsification.get("outcome")
    control_value = falsification.get("control_value")
    candidate_value = falsification.get("candidate_value")
    evidence = [
        f"control={falsification.get('control')}",
        f"prediction={falsification.get('prediction')}",
        f"outcome={outcome}",
    ]
    if not (_finite(control_value) and _finite(candidate_value)):
        return "inconclusive", [*evidence, "Control or candidate metric is undefined"]
    if outcome == "supported":
        return "passed", evidence
    if outcome == "falsified":
        return "failed", evidence
    return "inconclusive", evidence


def _gates_check(record: dict, report: dict) -> tuple[str, list[str]]:
    decision = record.get("decision")
    gates = report.get("gates") if isinstance(report, dict) else None
    if decision == "baseline":
        return "not_applicable", ["Baseline trial has no comparison gates"]
    if decision in (None, "pending", "calibration_pending"):
        return "pending", ["Trial has not completed"]
    if not isinstance(gates, dict) or not gates:
        if decision in ("invalid", "error"):
            return "failed", [f"Trial decision={decision}"]
        return "pending", ["No comparison gate results recorded"]
    failed = sorted(str(k) for k, v in gates.items() if v is False)
    if failed:
        return "failed", [f"failed_gates={failed}"]
    if all(v is True for v in gates.values()):
        return "passed", [f"gates={sorted(str(k) for k in gates)}"]
    return "inconclusive", ["Gate result is not boolean"]


def _stress_check(
    record: dict, report: dict, policy: dict, manifest: dict
) -> tuple[str, list[str]]:
    status = report.get("stress_status") if isinstance(report, dict) else None
    scenarios = report.get("scenarios") if isinstance(report, dict) else None
    configured = bool(
        isinstance(manifest.get("robustness"), dict)
        or manifest.get("robustness")
        or policy.get("stress_constraints")
    )
    if status is None:
        if configured:
            return "pending", ["Stress scenarios configured but no stress result recorded"]
        return "not_applicable", ["No stress scenarios configured"]
    evidence = [f"stress_status={status}"]
    if isinstance(scenarios, list) and scenarios:
        evidence.append(f"scenario_count={len(scenarios)}")
    if status == "passed":
        return "passed", evidence
    if status == "failed":
        return "failed", evidence
    if status == "pending":
        return "pending", evidence
    if status in ("diagnostic_only", "ineffective"):
        return "inconclusive", evidence
    return "inconclusive", evidence


def common_evidence_summary(
    record: dict,
    trial: tuple[dict, pl.DataFrame] | None,
    policy: dict,
    manifest: dict,
) -> dict:
    """Build a domain-agnostic evidence summary without treating missing evidence as a pass."""
    if not isinstance(record, dict):
        raise TypeError("Trial record must be an object")
    contract = resolve_research_contract(manifest)
    objective = str(policy.get("objective") or "maximize_sharpe")
    if objective.startswith("minimize_"):
        direction = "minimize"
        metric_name = objective.removeprefix("minimize_")
    else:
        direction = "maximize"
        metric_name = objective.removeprefix("maximize_")
    if not metric_name:
        metric_name = "sharpe"
        direction = "maximize"

    meta = _trial_meta(record, trial)
    value = None
    if trial is not None and _compare_trial_metric is not None:
        try:
            value = _compare_trial_metric(trial, metric_name)
        except Exception:
            value = None
    if value is None:
        scores = _parse_json(record.get("scores"), {})
        if isinstance(scores, dict) and metric_name in scores:
            value = scores[metric_name]
    if value is not None and not _finite(value):
        value = None

    observations = 0
    if trial is not None and isinstance(trial[1], pl.DataFrame):
        observations = len(trial[1])
    elif type(record.get("scored_bars")) is int:
        observations = record["scored_bars"]
    elif type(meta.get("scored_bars")) is int:
        observations = meta["scored_bars"]

    report = _parse_json(record.get("gates"), {})
    if not isinstance(report, dict):
        report = {}

    checks = []
    for check_id, (status, evidence) in (
        ("signal_check", _signal_check_status(record, meta)),
        ("control", _control_check(record, report)),
        ("gates", _gates_check(record, report)),
        ("stress", _stress_check(record, report, policy, manifest)),
    ):
        checks.append({"id": check_id, "status": status, "evidence": evidence})

    artifacts = record.get("artifacts")
    return {
        "profile": contract["profile"],
        "metric": {
            "name": metric_name,
            "direction": direction,
            "value": float(value) if _finite(value) else None,
        },
        "sample": {
            "observations": observations,
            "unit": contract["observation_unit"],
            "independent_unit": contract["independence_unit"],
        },
        "checks": checks,
        "artifacts": dict(artifacts) if isinstance(artifacts, dict) else {},
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _screen_status(screen: dict) -> str | None:
    if isinstance(screen.get("record"), dict):
        return screen["record"].get("status")
    return screen.get("status")


def _screen_id(screen: dict) -> object:
    return screen.get("screen_id") or screen.get("id")


def _record_artifacts_unverified(record: dict) -> str | None:
    decision = record.get("decision")
    if decision in (None, "pending", "calibration_pending", "error", "invalid"):
        return None
    artifacts = record.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        return "Completed trial has no artifact digests"
    if "result.json" not in artifacts:
        return "Completed trial lacks a result.json artifact digest"
    evidence = record.get("evidence")
    if not _nonempty_string(evidence):
        return "Completed trial lacks an evidence path"
    root = Path(evidence)
    if not root.is_dir():
        return None
    for name, expected in artifacts.items():
        if not _nonempty_string(name) or not _nonempty_string(expected):
            return "Invalid artifact digest entry"
        candidate = root / name
        if not candidate.is_file():
            return f"Missing artifact file: {name}"
        if _sha256_file(candidate) != expected:
            return f"Artifact digest changed: {name}"
    return None


def _diagnostics(record: dict, meta: dict) -> dict:
    diag = record.get("diagnostics")
    if not isinstance(diag, dict):
        diag = meta.get("diagnostics") if isinstance(meta.get("diagnostics"), dict) else {}
    return diag


def _benchmark_attribution(record: dict, report: dict) -> dict | None:
    for value in (
        record.get("benchmark_attribution"),
        record.get("benchmark_T000"),
        report.get("benchmark_attribution"),
        report.get("benchmark_T000"),
    ):
        if isinstance(value, dict) and "beta" in value:
            return value
    for bias in (record.get("selection_bias"), report.get("selection_bias")):
        if isinstance(bias, dict):
            value = bias.get("benchmark_T000") or bias.get("benchmark_attribution")
            if isinstance(value, dict) and "beta" in value:
                return value
    return None


def _normalized_ast(source: str) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    class Normalize(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            return ast.copy_location(ast.Constant(value="__CONST__"), node)

        def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
            if isinstance(node.operand, ast.Constant) and isinstance(
                node.operand.value, (int, float, complex)
            ):
                return ast.copy_location(ast.Constant(value="__CONST__"), node)
            return self.generic_visit(node)

    tree = Normalize().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.dump(tree, include_attributes=False)


def _parent_parameter_only(record: dict, parent: dict | None) -> bool:
    if not parent:
        return False
    current_path = record.get("parameters")
    parent_path = parent.get("parameters")
    if not (_nonempty_string(current_path) and _nonempty_string(parent_path)):
        return False
    try:
        current = Path(current_path).read_text()
        previous = Path(parent_path).read_text()
    except OSError:
        return False
    if current == previous:
        return False
    current_norm = _normalized_ast(current)
    previous_norm = _normalized_ast(previous)
    return current_norm is not None and current_norm == previous_norm


def _tokens(text: object) -> set[str]:
    if not isinstance(text, str):
        return set()
    stop = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
        "of", "on", "or", "that", "the", "to", "with", "vs", "using", "when", "if",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 1 and token not in stop
    }


def diagnose_routing_flags(
    records: list[dict],
    screens: list[dict],
    target: dict | None,
    policy: dict,
    manifest: dict,
) -> list[dict]:
    """Return deterministic, profile-driven protocol diagnostics."""
    records = [r for r in records if isinstance(r, dict)]
    screens = [s for s in screens if isinstance(s, dict)]
    manifest_mechanism = manifest.get("mechanism") if isinstance(manifest, dict) else None
    policy = policy if isinstance(policy, dict) else {}
    contract = resolve_research_contract(manifest if isinstance(manifest, dict) else {})
    scope = [target] if isinstance(target, dict) else records
    flags: list[dict] = []

    def add(flag: str, trial_id: object, reason: str, related: object = None) -> None:
        flags.append(
            {"flag": flag, "trial_id": trial_id, "reason": reason, "related_trial": related}
        )

    def mechanism_of(record: dict) -> str | None:
        value = record.get("mechanism_id")
        if _nonempty_string(value):
            return value
        if _nonempty_string(record.get("mechanism")):
            return record["mechanism"]
        return manifest_mechanism if _nonempty_string(manifest_mechanism) else None

    for record in scope:
        trial_id = record.get("trial_id")
        report = _parse_json(record.get("gates"), {})
        if not isinstance(report, dict):
            report = {}
        meta = _trial_meta(record, None)
        decision = record.get("decision")
        completed = decision not in (None, "pending", "calibration_pending", "error", "invalid")

        # Possible duplicate hashes.
        duplicate_bits = []
        related = None
        for key in ("signals_sha256", "returns_sha256"):
            value = record.get(key)
            if not _nonempty_string(value):
                continue
            match = next(
                (
                    r
                    for r in records
                    if r is not record
                    and r.get("trial_id") != trial_id
                    and r.get(key) == value
                ),
                None,
            )
            if match is not None:
                duplicate_bits.append(key)
                if related is None:
                    related = match.get("trial_id")
        if duplicate_bits:
            add(
                "possible_duplicate",
                trial_id,
                "Duplicate evidence hashes: " + ", ".join(duplicate_bits),
                related,
            )

        # Missing explicit control on non-baseline trials.
        if decision != "baseline" and record.get("kind") != "baseline":
            raw_control = record.get("control")
            control_spec = raw_control if isinstance(raw_control, dict) else None
            falsification = report.get("falsification") if isinstance(report, dict) else None
            control_ref = (
                (control_spec or {}).get("ref")
                or (falsification or {}).get("control")
                or record.get("parent_id")
            )
            valid_ref = (
                any(r.get("trial_id") == control_ref for r in records) if control_ref else False
            )
            if not control_ref or not valid_ref or not (control_spec or falsification):
                add(
                    "missing_control",
                    trial_id,
                    "Non-baseline trial lacks an explicit, resolvable control",
                    control_ref if isinstance(control_ref, str) else None,
                )

        # Confounded benchmark exposure.
        attribution = _benchmark_attribution(record, report)
        if attribution:
            beta = attribution.get("beta")
            intercept = attribution.get("annual_arithmetic_intercept")
            if _finite(beta) and abs(beta) >= 0.75:
                low_alpha = intercept is None or (_finite(intercept) and intercept <= 0.0)
                if low_alpha:
                    add(
                        "confounded_exposure",
                        trial_id,
                        f"High benchmark beta {beta:.3f} with low residual alpha {intercept!r}",
                        contract.get("benchmark"),
                    )

        # Unclear execution / signal replay / stress.
        unclear = []
        signal_status = record.get("signal_check")
        if isinstance(signal_status, dict):
            raw_status = signal_status.get("status")
            if raw_status == "failed":
                unclear.append("signal replay failed")
            elif raw_status == "manual" or raw_status not in ("matched", "attested"):
                raw_reviews = record.get("reviews", {})
                reviews = raw_reviews if isinstance(raw_reviews, dict) else {}
                sig_review = reviews.get("signals", {})
                verdict = sig_review.get("verdict") if isinstance(sig_review, dict) else None
                if raw_status == "manual" and verdict == "accept":
                    pass
                else:
                    unclear.append(f"signal replay {raw_status or 'pending'}")
        elif completed and decision != "baseline":
            unclear.append("signal replay evidence missing")
        stress_status = report.get("stress_status") if isinstance(report, dict) else None
        if stress_status in ("failed", "pending", "ineffective", "diagnostic_only"):
            unclear.append(f"stress {stress_status}")
        verification = report.get("signal_verification") if isinstance(report, dict) else None
        if verification in ("failed", "pending"):
            unclear.append(f"comparison signal verification {verification}")
        if unclear:
            add("unclear_execution", trial_id, "; ".join(dict.fromkeys(unclear)))

        # Provenance: unverified artifacts and pending screens.
        artifact_issue = _record_artifacts_unverified(record)
        if artifact_issue:
            add("incomplete_provenance", trial_id, artifact_issue)

        # Low independent sample.
        diag = _diagnostics(record, meta)
        trade_count = diag.get("trade_count") if isinstance(diag, dict) else None
        if trade_count is None and isinstance(meta.get("trade_count"), (int, float)):
            trade_count = meta["trade_count"]
        low_reasons = []
        min_trades = policy.get("min_trades", 0)
        min_trades_int = (
            int(min_trades)
            if isinstance(min_trades, int) and not isinstance(min_trades, bool)
            else 0
        )
        trade_floor = max(5, min_trades_int)
        if _finite(trade_count) and trade_count < trade_floor:
            low_reasons.append(f"trade_count={trade_count} below {trade_floor}")
        folds = report.get("folds") if isinstance(report, dict) else None
        min_folds = policy.get("min_fold_wins", 3)
        if isinstance(folds, list) and isinstance(min_folds, int) and len(folds) < min_folds:
            low_reasons.append(f"fold_count={len(folds)} below {min_folds}")
        if low_reasons:
            add("low_independent_sample", trial_id, "; ".join(low_reasons))

        # Purely diagnostic parameter-only AST difference against the parent revision.
        parent_id = record.get("parent_id")
        if parent_id:
            parent = next((r for r in records if r.get("trial_id") == parent_id), None)
            if _parent_parameter_only(record, parent):
                add(
                    "parameter_only",
                    trial_id,
                    "Revision changes only literal parameters relative to parent",
                    parent_id,
                )

    for screen in screens:
        status = _screen_status(screen)
        if status == "pending" or (
            status is None and screen.get("finished") is None and "status" not in screen
        ):
            sid = _screen_id(screen)
            add(
                "incomplete_provenance",
                sid,
                "Screen is pending and has no completed outcome",
                screen.get("mechanism_id"),
            )
        elif status == "completed":
            artifacts = screen.get("artifacts")
            if not isinstance(artifacts, dict) or not artifacts:
                add(
                    "incomplete_provenance",
                    _screen_id(screen),
                    "Completed screen has no artifact digests",
                    screen.get("mechanism_id"),
                )

    # Deduplicate stably while keeping deterministic order.
    seen = set()
    unique = []
    for item in flags:
        key = (item["flag"], item["trial_id"], item["reason"], item["related_trial"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    if unique:
        return unique
    if isinstance(target, dict) and target.get("trial_id") is not None:
        trial_id = target.get("trial_id")
    elif records:
        trial_id = records[-1].get("trial_id")
    else:
        trial_id = None
    return [
        {
            "flag": "ok",
            "trial_id": trial_id,
            "reason": "No protocol or diagnostic flags raised",
            "related_trial": None,
        }
    ]


def _unit_ns(dtype: pl.DataType) -> int:
    if isinstance(dtype, pl.Datetime):
        return {"ns": 1, "us": 1000, "ms": 1_000_000, "s": 1_000_000_000}[dtype.time_unit]
    return 1


def _time_series(
    name: str, dtype: pl.DataType, start_ns: int, spacing_ns: int, count: int
) -> pl.Series:
    grid = start_ns + np.arange(count, dtype=np.int64) * spacing_ns
    if isinstance(dtype, pl.Date):
        return pl.Series(name, grid // 86_400_000_000_000).cast(pl.Date)
    if isinstance(dtype, pl.Datetime):
        return pl.Series(name, grid // _unit_ns(dtype)).cast(dtype)
    if dtype.is_integer():
        return pl.Series(name, grid).cast(dtype)
    if dtype.is_float():
        return pl.Series(name, grid.astype(np.float64)).cast(dtype)
    return pl.Series(name, [None] * count, dtype=dtype)


def _coerce_series(name: str, values, dtype: pl.DataType) -> pl.Series:
    try:
        return pl.Series(name, values).cast(dtype)
    except Exception:
        return pl.Series(name, [None] * len(values), dtype=dtype)


def synthesize_fixture(
    development_path: Path,
    out_parquet: Path,
    manifest: dict,
    *,
    rows: int = 64,
    seed: int = 0,
) -> dict:
    """Synthesize a schema-compatible deterministic fixture without copying real values."""
    development_path = Path(development_path)
    out_parquet = Path(out_parquet)
    if type(rows) is not int or rows < 1:
        raise ValueError("rows must be a positive integer")
    if not development_path.is_file():
        raise ValueError(f"Development snapshot not found: {development_path}")
    schema = pl.read_parquet_schema(development_path)
    names = schema.names()
    lower_names = {name.lower(): name for name in names}

    timestamp_name = next(
        (
            lower_names[key]
            for key in ("timestamp", "ts_event", "time", "datetime")
            if key in lower_names
        ),
        None,
    )
    symbol_name = next(
        (lower_names[key] for key in ("symbol", "instrument", "ticker") if key in lower_names),
        None,
    )
    symbols: list[object] = [None]
    if symbol_name is not None:
        symbol_series = pl.read_parquet(development_path, columns=[symbol_name])[symbol_name]
        values = []
        seen = set()
        for value in symbol_series.unique(maintain_order=True).to_list():
            key = repr(value)
            if key not in seen:
                seen.add(key)
                values.append(value)
        if values:
            symbols = values
    n_symbols = len(symbols)
    total_rows = rows * n_symbols

    start_ns = 0
    spacing_ns = 3_600_000_000_000
    if timestamp_name is not None:
        ts_series = pl.read_parquet(development_path, columns=[timestamp_name])[timestamp_name]
        if len(ts_series):
            if isinstance(ts_series.dtype, pl.Datetime) or ts_series.dtype.is_integer():
                physical = ts_series.cast(pl.Int64).to_numpy()
                unit = _unit_ns(ts_series.dtype)
                start_ns = int(physical[0]) * unit
                diffs = np.diff(physical)
                positive = diffs[diffs > 0]
                if len(positive):
                    spacing_ns = int(np.median(positive)) * unit
            elif isinstance(ts_series.dtype, pl.Date):
                physical = ts_series.cast(pl.Date).cast(pl.Int64).to_numpy()
                start_ns = int(physical[0]) * 86_400_000_000_000
                diffs = np.diff(physical)
                positive = diffs[diffs > 0]
                if len(positive):
                    spacing_ns = int(np.median(positive)) * 86_400_000_000_000
    if spacing_ns <= 0:
        spacing_ns = 3_600_000_000_000
    price_precision = manifest.get("price_precision", 8) if isinstance(manifest, dict) else 8
    if type(price_precision) is not int or price_precision < 0 or price_precision > 12:
        price_precision = 8
    tick = 10.0 ** (-price_precision) if price_precision else 1.0

    def rng_for(name: str, symbol_index: int = 0) -> np.random.Generator:
        offset = int(hashlib.sha256(f"{name}:{symbol_index}".encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed + offset)

    # Per-symbol synthetic OHLC in time-major flattening order.
    price_by_symbol: dict[str, np.ndarray] = {}
    for sym_index, symbol in enumerate(symbols):
        rng = rng_for("ohlc", sym_index)
        returns = rng.normal(0.0, 0.01, rows)
        close = 100.0 * np.exp(np.cumsum(returns))
        close = np.maximum(np.round(close, price_precision), tick)
        open_ = np.round(
            np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.0005, rows)),
            price_precision,
        )
        open_ = np.maximum(open_, tick)
        high = np.round(
            np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.002, rows))),
            price_precision,
        )
        low = np.round(
            np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.002, rows))),
            price_precision,
        )
        high = np.maximum(high, np.maximum(open_, close))
        low = np.minimum(low, np.minimum(open_, close))
        low = np.maximum(low, tick)
        price_by_symbol[symbol] = np.stack([open_, high, low, close], axis=1)  # (rows, 4)

    def flatten_symbol(matrix: np.ndarray) -> np.ndarray:
        # matrix shape (rows, n_symbols) -> time-major (rows*n_symbols,)
        return matrix.reshape(total_rows)

    columns: dict[str, pl.Series] = {}
    ts_values: pl.Series | None = None
    for name in names:
        dtype = schema[name]
        lower = name.lower()
        if name == timestamp_name:
            assert timestamp_name is not None
            ts_values = _time_series(name, dtype, start_ns, spacing_ns, rows)
            repeated = ts_values.to_numpy()
            if isinstance(dtype, pl.Datetime) or dtype.is_integer() or isinstance(dtype, pl.Date):
                raw = ts_values.cast(pl.Int64).to_numpy()
                series = pl.Series(name, np.repeat(raw, n_symbols)).cast(dtype)
            else:
                series = pl.Series(
                    name, [ts_values[i % rows] for i in range(total_rows)]
                ).cast(dtype)
            columns[name] = series
            continue
        if name == symbol_name:
            repeated = np.tile(np.array(symbols, dtype=object), rows)
            columns[name] = _coerce_series(name, repeated.tolist(), dtype)
            continue
        if lower in ("open", "high", "low", "close"):
            index = ("open", "high", "low", "close").index(lower)
            if n_symbols == 1:
                values = price_by_symbol[symbols[0]][:, index]
            else:
                values = np.stack(
                    [price_by_symbol[symbol][:, index] for symbol in symbols], axis=1
                ).reshape(total_rows)
            columns[name] = _coerce_series(name, values.tolist(), dtype)
            continue
        if lower == "volume":
            rng = rng_for(name)
            base = rng.lognormal(mean=math.log(100.0), sigma=0.4, size=rows)
            values = np.tile(base, n_symbols)
            columns[name] = _coerce_series(name, values.tolist(), dtype)
            continue
        if lower == "mark_px":
            rng = rng_for(name)
            if n_symbols == 1:
                closes = price_by_symbol[symbols[0]][:, 3]
            else:
                closes = np.stack(
                    [price_by_symbol[symbol][:, 3] for symbol in symbols], axis=1
                ).reshape(total_rows)
            noisy = closes * (1.0 + rng.normal(0.0, 0.0002, total_rows))
            values = np.maximum(np.round(noisy, price_precision), tick)
            columns[name] = _coerce_series(name, values.tolist(), dtype)
            continue
        if lower == "spread":
            rng = rng_for(name)
            if n_symbols == 1:
                closes = price_by_symbol[symbols[0]][:, 3]
            else:
                closes = np.stack(
                    [price_by_symbol[symbol][:, 3] for symbol in symbols], axis=1
                ).reshape(total_rows)
            spread_raw = closes * np.abs(rng.normal(0.0005, 0.0001, total_rows))
            values = np.maximum(np.round(spread_raw, price_precision), tick)
            columns[name] = _coerce_series(name, values.tolist(), dtype)
            continue
        if lower in ("funding", "funding_settlement"):
            rng = rng_for(name)
            per_row = rng.normal(0.0, 0.0001, rows)
            if lower == "funding_settlement":
                sparse_list = [
                    float(per_row[i]) if i % 8 == 0 else None
                    for i in range(rows)
                    for _ in range(n_symbols)
                ]
                columns[name] = _coerce_series(name, sparse_list, dtype)
            else:
                values = np.repeat(per_row, n_symbols)
                columns[name] = _coerce_series(name, values.tolist(), dtype)
            continue
        if lower.startswith(("p_", "prob")):
            rng = rng_for(name)
            values = rng.uniform(0.01, 0.99, total_rows)
            columns[name] = _coerce_series(name, values.tolist(), dtype)
            continue
        if lower == "ts_init":
            per_bar = _time_series(name, dtype, start_ns, spacing_ns, rows)
            if isinstance(dtype, (pl.Datetime, pl.Date)) or dtype.is_integer():
                raw = per_bar.cast(pl.Int64).to_numpy()
                columns[name] = pl.Series(name, np.repeat(raw, n_symbols)).cast(dtype)
            else:
                columns[name] = _coerce_series(
                    name, [per_bar[i // n_symbols] for i in range(total_rows)], dtype
                )
            continue
        if lower in ("published_ns", "revision_ns", "membership_known_ns", "action_known_ns") or (
            "publish" in lower or "revision" in lower
        ):
            # PIT clocks must satisfy published_ns <= revision_ns <= timestamp.
            bar_ns = np.repeat(start_ns + np.arange(rows, dtype=np.int64) * spacing_ns, n_symbols)
            if "publish" in lower:
                vals = bar_ns - min(max(1, spacing_ns // 4), max(0, start_ns))
            else:
                vals = bar_ns
            if isinstance(dtype, pl.Datetime):
                unit = _unit_ns(dtype)
                columns[name] = pl.Series(name, vals // unit).cast(dtype)
            elif isinstance(dtype, pl.Date):
                columns[name] = pl.Series(name, vals // 86_400_000_000_000).cast(dtype)
            elif dtype.is_integer():
                columns[name] = pl.Series(name, vals).cast(dtype)
            else:
                columns[name] = _coerce_series(name, vals.tolist(), dtype)
            continue
        if dtype == pl.Boolean:
            columns[name] = _coerce_series(name, [i % 2 == 0 for i in range(total_rows)], dtype)
        elif dtype.is_integer():
            rng = rng_for(name)
            if lower.endswith("flag") or lower.startswith("is_"):
                values = (np.arange(total_rows) % 2 == 0).astype(np.int64)
            else:
                values = rng.integers(0, 10, total_rows)
            columns[name] = _coerce_series(name, values.tolist(), dtype)
        elif dtype.is_float():
            rng = rng_for(name)
            values = rng.normal(0.0, 1.0, total_rows)
            columns[name] = _coerce_series(name, values.tolist(), dtype)
        elif isinstance(dtype, (pl.Datetime, pl.Date)):
            columns[name] = _time_series(name, dtype, start_ns, spacing_ns, total_rows)
        elif dtype in (pl.String, pl.Utf8) or isinstance(dtype, (pl.Categorical, pl.Enum)):
            columns[name] = _coerce_series(name, [f"SYN{i % 4}" for i in range(total_rows)], dtype)
        else:
            columns[name] = pl.Series(name, [None] * total_rows, dtype=dtype)

    # Ensure PIT clock ordering if both a published and a revision column are present.
    publish_names = [n for n in names if "publish" in n.lower()]
    revision_names = [n for n in names if "revision" in n.lower()]
    if publish_names and revision_names:
        pub = publish_names[0]
        rev = revision_names[0]
        try:
            pub_vals = columns[pub].to_numpy()
            rev_vals = columns[rev].to_numpy()
            if np.issubdtype(pub_vals.dtype, np.datetime64) or np.issubdtype(
                rev_vals.dtype, np.datetime64
            ):
                pub_num = columns[pub].cast(pl.Int64).to_numpy()
                rev_num = columns[rev].cast(pl.Int64).to_numpy()
                if np.any(pub_num > rev_num):
                    columns[rev] = _time_series(
                        rev, schema[rev], int(pub_num[0]) + 1, spacing_ns, total_rows
                    )
            else:
                if np.any(pub_vals > rev_vals):
                    columns[rev] = _coerce_series(
                        rev, (pub_vals.astype(np.int64) + 1).tolist(), schema[rev]
                    )
        except Exception:
            pass

    frame = pl.DataFrame({name: columns[name] for name in names})
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out_parquet)
    fixture_sha = _sha256_file(out_parquet)
    column_meta = {name: str(schema[name]) for name in names}
    return {
        "path": out_parquet.as_posix(),
        "sha256": fixture_sha,
        "rows": total_rows,
        "rows_per_symbol": rows,
        "symbols": [s for s in symbols if s is not None] if symbol_name is not None else [],
        "columns": column_meta,
        "column_names": names,
        "schema": [{"name": name, "dtype": column_meta[name]} for name in names],
        "spacing_ns": spacing_ns,
        "seed": seed,
        "price_precision": price_precision,
    }
