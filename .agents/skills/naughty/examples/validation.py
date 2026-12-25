"""Run beside minimal_offline.py. Synthetic validation smoke test with a fresh ledger."""

from pathlib import Path
from tempfile import TemporaryDirectory

from minimal_offline import FEES, SYMBOL, TIMEFRAME, load_data, trend

import naughty as nt

if __name__ == "__main__":
    plan = trend().inspect(timeframe=TIMEFRAME, symbol=SYMBOL)
    assert plan.traded_symbols == (SYMBOL,) and not plan.warnings
    data = load_data()
    grid = nt.sweep(trend, timeframe=TIMEFRAME, symbol=SYMBOL, data=data, fees=FEES, max_workers=1)
    for run in grid.results:
        print(run.params, run.diagnose()["diagnostics"])

    ledger = nt.validation.ReturnLedger.from_runs(grid)
    with TemporaryDirectory(prefix="naughty-demo-") as tmp:
        path = ledger.save(Path(tmp) / "returns.parquet")
        restored = nt.validation.ReturnLedger.load(path)
        assert restored.to_polars().equals(ledger.to_polars())
        print(path)

    # grid.dsr() uses empirical correlated Sharpes; best.validate() uses independent variance.
    print(grid.dsr(seed=42).summary())
    best = grid.best()
    print(best.validate(n_trials=len(grid.results), seed=42).summary())
    selected = trend(**best.params)
    stress = nt.stress_test(
        selected, data=data, symbol=SYMBOL, timeframe=TIMEFRAME, fees=FEES, multipliers=(1.0, 2.0)
    )
    baseline = stress.points[0].result
    assert baseline.final_equity == best.final_equity
    assert baseline.diagnose()["trade_count"] == best.diagnose()["trade_count"]
    print(stress.summary())
    parity = nt.verify_parity(selected, data={SYMBOL: data}, timeframe=TIMEFRAME, fees=FEES)
    assert parity.passed and parity.trade_parity_checked, (
        parity.mismatches,
        parity.warmup_trades_skipped,
    )
