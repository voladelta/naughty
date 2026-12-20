# Historical data preflight

After structural inspection, check each immutable snapshot before scoring any strategy. Record the source, retrieval time, symbol mapping, data revision, and the following evidence.

1. **Availability.** Confirm the provider's timestamp definition, timezone, and publication delays. For explicit OHLCV use `bar_timestamps="open"` for interval starts or `"close"` (default) for ends. The runner shifts opens by one interval, honors later `ts_init` values, and rejects timestamps outside the `int64` nanosecond range (including strings that would wrap). Check a known event by hand, including higher-timeframe closes and reference publication times. Keep the same clock in validation.
2. **Coverage.** Compare requested and actual first/last available bars per symbol against the session calendar. Investigate duplicate timestamps, gaps, unexpected cadence and zero volume. Count forward-filled bars after alignment and longest stale streaks. Record missing-bar policy and `ffill_limit`.
3. **Inputs.** Match the bound plan's required streams to actual columns, derived streams and provider capabilities. Check finite coverage, units, publication lag and freshness during the scoring window. Verify funding settlement events separately from forward-filled rates.
4. **Universe.** Record historical constituents, listings, delistings, discovery source and eligible counts through time. Flag current-only catalogs and incomplete caches. Check overlap across instruments and references.
5. **Warmup.** Provide history for each `plan.warmup_by_tf` entry, universe seasoning and sparse windows. Confirm when each signal first becomes finite. Exclude warmup from comparisons. Keep sealed holdouts outside development files.

## Local files

For a multi-symbol campaign use `--panel` to report each symbol separately and hash the entire file. Each `--require` then applies to all symbols. Check symbol-specific streams separately.

Run [audit_data.py](../scripts/audit_data.py) once per single-symbol CSV or Parquet, using the installed Naughty version matching the skill.

```sh
uv run python .agents/skills/naughty/scripts/audit_data.py data/BTC.parquet \
  --timeframe 1h --bar-timestamps open --require oi > BTC.audit.json
```

`--bar-timestamps` is required. Repeat `--require` for case-sensitive auxiliary numeric columns (excludes OHLCV). The helper reads the whole file, uses runner normalization and reports its SHA-256, UTC availability range, interval irregularities (`intervals_longer_than_step`, `intervals_off_cadence`, `timestamps_off_grid`) and finite auxiliary counts. CSV headers must be unique ignoring case. ISO timestamps are parsed at nanosecond precision. Use exact lowercase numeric `funding`, `funding_settlement`, `spread` and `mark_px` fields when supplied. Preserve sparse nulls with a numeric schema. Reject Boolean OHLCV columns. A whole-file finite count can come entirely from warmup. When campaign spread costs are enabled, verify finite, nonnegative spread on every scored row. Invalid bars, duplicate effective times and missing or wholly non-finite required columns produce a nonzero exit.

`audit_data.py` hashes the raw file without rewriting timestamps. For `evaluate.py`, confirm the provider convention and supply a Parquet file with UTC datetime close times in `timestamp`. It rejects `ts_event` and cannot infer open versus close labels. Convert open labels once, preserving the original `ts_init` publication times. Availability is `max(timestamp, ts_init)` when both exist. Re-audit with `--bar-timestamps close` before copying `sha256` into `manifest.json`.

Check warnings for repeated or out-of-order event times hidden by publication delays. `input_sorted` and interval counts describe availability. Campaign snapshots also require strictly increasing UTC event timestamps. Investigate infinite funding rates and negative spreads even when finite values elsewhere satisfy `--require`.

Review partial coverage and gaps against expected closures and feed latency. Normalization sorts rows. The report cannot infer the timestamp convention, validate provider provenance, or measure subsequent engine fills. Resolve material issues or state which conclusions they prevent.
