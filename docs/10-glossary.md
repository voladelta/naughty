# Glossary

## Strategy modes and universes

| Term | Meaning |
| --- | --- |
| [Mode A](4.2-order-management-mode-a-executor.md) | Entry and exit rules with position sizing and optional protective orders. |
| [Mode B](4.3-order-management-mode-b-executor-and-rebalancer.md) | Signed target weights. Rebalancing trades the difference from current exposure. |
| [PIT universe](3.2-pit-universe-and-portfolio-models.md) | Point-in-time selection from a candidate pool using only observations available at each decision. Include historically delisted instruments when reconstructing the pool. |
| Reconstitution | Updating membership. The rebalance clock can run at a different frequency. |
| Hysteresis | A buffer allowing incumbents to remain near a ranking cutoff, reducing turnover. |
| [Bar age](1.3-core-concepts-causality-mode-a-vs-mode-b.md) | `listing_age()` measures elapsed days, `active_age()` counts consecutive active bars and `stale_bars()` counts consecutive forward-fills. |
| [Sleeve](../src/naughty/portfolio.py) | One component of a composite portfolio, with its own allocation and signal logic. |
| Gross and net exposure | Gross sums absolute weights. Net sums signed weights. Equal long and short exposures can give zero net with substantial gross exposure. |

## Expressions and data

| Term | Meaning |
| --- | --- |
| [AST](../src/naughty/expr/ast.py) | Abstract syntax tree describing a calculation. An `Expr` represents a value to evaluate later. |
| [Cross-section](2.4-cross-sectional-operators-cs.md) | Values across eligible symbols at one decision time. Access operators through `.cs`. |
| [Adapter](5.1-adapter-base-infrastructure.md) | Provider that declares capabilities and supplies historical data or other supported feeds. |
| Reference symbol | An instrument used as an input without being traded. Its data still needs coverage and warmup. |
| [Auxiliary stream](2.5-market-data-streams-and-funding.md) | A series beyond OHLCV, such as open interest, premium or spread. |
| Funding signal and settlement | `funding` is a rate available to a strategy. `funding_settlement` records the rates used to book cash flows. |
| Basis point | One hundredth of a percentage point. `nt.bps(10)` is 0.001. A `pct=0.02` stop uses 2%, while an offset uses price units. |

## Compiler and execution

| Term | Meaning |
| --- | --- |
| [StrategyPlan](3.3-strategy-plan-and-static-inspection.md) | Static description of symbols, streams, resolutions and history required by a strategy. |
| [Tape and CSE](4.1.1-tapes-precompute-hydration-and-valuation.md) | The tape evaluates expressions in slots. Common subexpression elimination lets repeated calculations share a slot. |
| Warmup and hydration | Warmup supplies the initial observations. Hydration uses history to initialize runtime state before processing new decisions. |
| [OMS](4-compiler-and-execution-engine.md) | Order management system tracking orders, fills, cancellations and position changes. |
| OCO | One cancels the other. A fill on one side triggers cancellation of its sibling. |
| Scale-out | Partial exit that leaves a remaining position to manage. |
| [Quantization](4.5-instrument-primitives-and-quantization.md) | Aligning a price or quantity to the instrument's permitted increments. |
| [Reduce-only](4.4-risk-guards-and-oms-invariants.md) | An order intended to shrink or close an existing position. Execution still depends on the venue. |

## Live runtime artifacts

- The [state directory](8.3-state-directory-locking-and-control-requests.md) holds the run lock, checkpoints and control requests. Managed runs use `run.json` for metadata and `events.jsonl` for events.
- A [checkpoint](4.1.2-checkpointing-and-state-persistence.md) saves strategy state. A plan fingerprint checks compatibility. Restoring an open paper account also requires matching execution state.
- The [ledger](8.4-ledger-funding-attribution-and-watchdog.md) stores accounting records in SQLite (`ledger.db`). WAL means write-ahead logging.
- A [halt](8.5-service-supervision-reporting-and-ops.md) restricts new exposure. Flatten requests order cancellation and position closure. Confirm fills before treating the account as flat.
- [Parity](8.6-signal-feed-and-backtest-live-parity.md) compares batch, hydrated and restarted execution on shared history. Check trade coverage separately.

## Validation acronyms

| Term | Question |
| --- | --- |
| PSR, probabilistic Sharpe ratio | How likely is the Sharpe ratio to exceed a benchmark under the estimator's assumptions? |
| MinTRL, minimum track record length | How many observations would support that level of confidence? |
| DSR, deflated Sharpe ratio | How much evidence remains after accounting for selection across trials? |
| CSCV and PBO | Combinatorially symmetric cross-validation estimates the probability of backtest overfitting from out-of-sample ranks of in-sample winners. Each subset uses its own blocks. Tied winners share the split equally within 32 float64 epsilons at the score scale (minimum scale 1). The result reports their split frequency in `tie_frequency`. |
| LOBO, leave one block out | Does omitting a particular period materially alter the result? |
| MCPT, Monte Carlo permutation test | How often does a permuted market produce a result at least as strong? |
| WFA, walk-forward analysis | How does a rule selected on training data perform in later windows? |

See [statistical tests](7.1-layer-1-statistical-tests.md) for saved-result checks
and [engine validators](7.2-layer-2-engine-validators.md) for reruns.
