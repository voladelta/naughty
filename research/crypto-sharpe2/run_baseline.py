import runpy

import naughty as nt

ns = runpy.run_path("research/crypto-sharpe2/baseline_strategy.py")
strategy = ns["strategy"]
strategy.inspect(timeframe="4h")
result = nt.run(
    strategy,
    timeframe="4h",
    symbol="BTCUSDT",
    start="2023-01-01",
    end="2025-12-31",
)
print(result.summary())
print(result.diagnose())
