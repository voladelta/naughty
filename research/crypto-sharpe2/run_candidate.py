import runpy

import naughty as nt

ns = runpy.run_path("research/crypto-sharpe2/strategy.py")
strategy = ns["strategy"]
strategy.inspect(timeframe="4h")
result = nt.run(
    strategy,
    timeframe="4h",
    symbols=ns["SYMBOLS"],
    start="2023-01-01",
    end="2025-12-31",
)
print(result.summary())
print(result.diagnose())
