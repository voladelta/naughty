import json
import runpy
from pathlib import Path

import naughty as nt


def main() -> None:
    root = Path(__file__).resolve().parent
    ns = runpy.run_path(str(root / "strategy.py"))
    template = ns["integrated_funding"]

    where = lambda p: (
        p.universe_top == 0
        and p.top_n == 3
        and p.smooth in (42, 84)
        and p.momentum_weight in (0.25, 0.5, 0.75)
        and p.lowvol_weight in (0.15, 0.25, 0.35)
        and p.rebalance in ("2d", "4d")
    )
    grid = nt.sweep(
        template,
        timeframe="4h",
        symbols=ns["SYMBOLS"],
        start="2023-01-01",
        end="2025-12-31",
        where=where,
        max_workers=4,
    )

    table = grid.to_polars(sort_by="sharpe", descending=True)
    table.write_csv(root / "sweep.csv")
    grid.export_returns(root / "returns_ledger.parquet", code_version="local")

    lines = ["SWEEP TABLE\n" + str(table)]
    best = grid.best("sharpe")
    lines.append("\nBEST SHARPE\n" + str(best.summary()))
    lines.append("\nDIAGNOSE\n" + str(best.diagnose()))
    lines.append("\nEFFECTIVE TRIALS\n" + str(grid.effective_trials().summary()))
    lines.append("\nDSR\n" + str(grid.dsr().summary()))
    lines.append("\nRADEMACHER\n" + str(grid.rademacher().summary()))
    lines.append("\nPBO\n" + str(grid.pbo(n_partitions=16).summary()))
    lines.append("\nPLATEAU\n" + str(grid.plateau("sharpe").summary()))
    (root / "sweep_report.txt").write_text("\n".join(lines))

    diag = best.diagnose()
    meta = {
        "best_params": best.params,
        "best_sharpe": diag["sharpe"],
        "best_trades": diag["trade_count"],
        "rows": table.height,
    }
    (root / "best.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))
    print("\n".join(lines[-10:]))


if __name__ == "__main__":
    main()
