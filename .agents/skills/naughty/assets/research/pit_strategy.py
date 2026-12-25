"""Illustrative hourly PIT portfolio. Replace the example choices before init."""

import naughty as nt

# Rank by trailing quote turnover at each reconstitution, using only observed bars.
turnover = (nt.close * nt.volume).sma(24)
pool = nt.Universe.top_k(3, by=turnover, where=turnover > 0, every="24h", min_size=2)
weights = nt.close.ret(12).cs.long_short(top=1, bottom=1, gross=1.0)
strategy = nt.Strategy("pit_momentum").universe(pool).weights(weights, every="6h")
