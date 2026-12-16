import json
import runpy
from pathlib import Path

import naughty as nt


def main():
    ROOT = Path(__file__).resolve().parent
    ns = runpy.run_path(str(ROOT / "strategy.py"))
    template = ns["funding_carry"]
    symbols = ns["SYMBOLS"]

    where = lambda p: (
        p.gross == 1.0
        and p.max_abs == 0.10
        and p.construction == "topbottom"
        and p.top_n == 3
        and p.drift == 0.05
        and p.smooth in (12, 42, 84, 168, 336)
        and p.rebalance in ("2d", "4d")
    )

    grid = nt.sweep(
        template,
        timeframe="4h",
        symbols=symbols,
        start="2023-01-01",
        end="2025-12-31",
        where=where,
        max_workers=2,
    )

    table = grid.to_polars(sort_by="sharpe", descending=True)
    table.write_csv(ROOT / "sweep.csv")
    grid.export_returns(ROOT / "returns_ledger.parquet", code_version="local")

    lines = []
    lines.append("SWEEP TABLE\n" + str(table))
    for metric in ("sharpe", "total_return"):
        best = grid.best(metric)
        lines.append(f"\nBEST {metric}\n" + str(best.summary()))
        lines.append("\nDIAGNOSE\n" + str(best.diagnose()))
    lines.append("\nEFFECTIVE TRIALS\n" + str(grid.effective_trials().summary()))
    lines.append("\nDSR\n" + str(grid.dsr().summary()))
    lines.append("\nRADEMACHER\n" + str(grid.rademacher().summary()))
    lines.append("\nPBO\n" + str(grid.pbo(n_partitions=16).summary()))
    lines.append("\nPLATEAU\n" + str(grid.plateau("sharpe").summary()))
    (ROOT / "sweep_report.txt").write_text("\n".join(lines))

    best = grid.best("sharpe")
    diag = best.diagnose()
    meta = {
        "best_params": best.params,
        "best_sharpe": diag["sharpe"],
        "best_trades": diag["trade_count"],
        "rows": table.height,
    }
    (ROOT / "best.json").write_text(json.dumps(meta, indent=2, default=str))
    print("\n".join(lines[-12:]))
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
