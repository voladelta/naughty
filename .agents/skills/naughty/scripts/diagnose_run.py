"""Summarize a compiled res.diagnose(), naughty backtest --json, or result.json payload.

Native non-compiled BacktestResult dicts omit 7 of the 10 execution counters checked below.
"""

import argparse
import json
from pathlib import Path

CHECKS = {
    "order_rejections": "Check venue constraints, quantity and price increments.",
    "order_denials": "Inspect risk limits and available capital.",
    "rebalance_timeouts": "Review unfilled legs and synchronized bar availability.",
    "late_bars": "Check timestamps, feed lag and synchronization windows.",
    "risk_blocks": "Compare proposed exposure with risk limits.",
    "risk_trips": "Identify the triggered breaker before resuming.",
    "emergency_flattens": "Reconcile the exit with risk and position records.",
    "dust_skips": "Compare target sizes with minimum trade sizes.",
    "conflict_skips": "Inspect simultaneous entry conditions and conflict policy.",
    "universe_drop_exits": "Reconcile exits with membership and staleness rules.",
}


def diagnose(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise TypeError("Expected a JSON object.")
    data = payload if "trade_count" in payload else payload.get("diagnostics")
    if not isinstance(data, dict):
        raise TypeError("Expected res.diagnose() or backtest JSON.")
    findings = []
    for name in ("trade_count", *CHECKS):
        count = data.get(name)
        if type(count) is not int or count < 0:
            raise ValueError(f"Missing or invalid counter: {name}")
        if name == "trade_count":
            if not count:
                findings.append("Zero trades. Trace signals, eligibility and pending orders.")
        elif count:
            findings.append(f"{name}={count}. {CHECKS[name]}")
    return {"trade_count": data["trade_count"], "review": findings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        report = diagnose(json.loads(args.file.read_text(encoding="utf-8")))
    except (TypeError, ValueError, OSError) as e:
        parser.error(str(e))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
