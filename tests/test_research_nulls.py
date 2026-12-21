"""Exercise the calibration runner at small scale, including parallel reproducibility."""

import json
import subprocess
import sys
from pathlib import Path


def test_synthetic_campaign_replay(tmp_path):
    runner = Path(__file__).with_name("research_nulls.py")
    results = []
    for workers in (1, 2):
        output = tmp_path / f"replay-{workers}.json"
        subprocess.run(
            [
                sys.executable,
                str(runner),
                "--replicates",
                "1",
                "--budgets",
                "1",
                "--workers",
                str(workers),
                "--output",
                str(output),
            ],
            check=True,
            timeout=120,
        )
        results.append(json.loads(output.read_text()))
    assert results[0] == results[1]
    summary = results[0]["summary"]
    assert len(summary) == 8
    assert summary["lookahead/1"]["leakage_rejected"] == 1
    assert summary["identical/1"]["selected"] == 0
    assert set(summary["ar/1"]["reference_coverage"]) == {"4", "16"}
