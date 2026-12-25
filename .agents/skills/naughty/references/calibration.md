# Synthetic bootstrap calibration

Use `calibration` in `gates.json` for a CAGR campaign when a stationary
seasonal Gaussian log-return process against flat cash is a defensible null.
Describe why this approximates the claim in the research plan before `init`.
For example, freeze the following field alongside the other policy fields:

```json
"calibration": {"lag": 21, "rho": 0.8, "seed": 91200, "replications": 1000}
```

Leave `calibration` unset for unsupported claims including Sharpe; empirical
coverage then stays null.

## Preflight, power, and null design

Preflight prints a calibration plan before evaluating the baseline.
For adjusted tail `q`, let `f = 1 - q - min(0.02, q)`. Even perfect coverage
requires `ceil(1.96^2 * f / (1 - f))` replications to clear the Wilson floor.
Initialization rejects counts below this minimum or `1,000`, whichever is
higher. Budget `64` with one baseline and `alpha = 0.05` requires `2,494` paths.
The recommended `16,955` paths give about 83% probability of clearing the
floor **if true coverage equals nominal**. The planner starts with a normal
approximation and checks the binomial probability at the recommended count,
increasing by 5% until it reaches 80%. Discrete power can vary between
adjacent counts. This measures calibration precision, separate from power
to detect an edge. More simulations cannot repair a biased interval.

Inspect `power_at_configured_replications` and `power_warning` in the plan.
The `2,494`-path minimum above gives only 14.67% power under nominal coverage.
The warning threshold is 80%. The initialization report extrapolates
`estimated_uncached_seconds` from three paths on the current machine using
the actual scored clock, bootstrap policy and draws. Timing is approximate
and excluded from the journal comparison. The pilot contributes no hits
to the final counts.

If extra trials tighten the tail after initialization, the frozen rule raises
replications only as needed to preserve feasibility, alongside the existing
draw correction. The comparison records actual counts and the revised plan.
Estimate the computational cost before declaring the initial search budget.

The null starts independent seasonal chains in stationarity at zero mean
and 1% marginal per-bar log standard deviation. Choose a positive lag
shorter than the sample, `0 <= rho < 1`, a nonnegative seed and at least
`1,000` paths. Set `rho` to zero for IID. Set `known_lags` separately to test
the rule with explicit knowledge of the seasonal period. The evaluator
replays the actual duration, block rules, method, draw count, bootstrap
seed and adjusted tail. Runtime scales with replications and draws.
Each path counts once. The smallest lower bound must cover zero because
a positive claim requires every length to clear zero. The comparison
stores the specification, hits, coverage, 95% Wilson interval and design
digest in the campaign journal. This is a marginal check of a zero-growth
bound. Selection, nonzero hurdles, risky benchmarks and actual strategy
returns require separate evidence.

The coverage floor is nominal confidence less the smaller of two percentage
points and the adjusted tail probability. This operational tolerance limits
the allowed excess error to at most one additional nominal tail. An interval
entirely below the floor yields `insufficient_evidence`, blocks qualification
before holdout access and cannot be overridden. An interval crossing the floor
is inconclusive. Even an interval entirely above the floor cannot establish
that the null represents the strategy. Record selection risk separately.

## Recovery and cache

The first comparison stores both coverage counts in
`.naughty-calibration.sqlite3` in the working directory. Subsequent CLI
processes reuse the row only for a matching manifest digest, policy
(including both seeds), sample length, duration, tail, runtime versions,
evaluator digest and implementation fingerprints. A transaction serializes
writers. A failed simulation publishes no partial result. The comparison
includes the design and artifact hashes and remains reproducible without
the cache. Use only a trusted local cache. Checksums detect accidental
changes and cannot authenticate a writer. On checksum failure, stop
writers and move only `.naughty-calibration.sqlite3` and its SQLite side
files to a quarantine directory. Preserve the journal and frozen evidence.

If calibration fails after evaluation, `campaign.py status` reports
`calibration_pending`. The attempt still counts. The journal pins the saved
artifacts and calibration design and blocks further selection and new runs.
Restore the original runtime, resolve the cache or simulation failure and
run `uv run python campaign.py finish T001` with the affected trial ID.
This replays the comparison from verified files without executing strategy
code. Repeated failures leave the same attempt open. For a failure during
a read-only comparison or ranking, retry the original command after repair.
