# Calibrating the research campaign

Run the offline experiment from the project root with the locked environment.

```sh
uv run python tests/research_nulls.py --seed 81000 --replicates 64 --budgets 1 4 --workers 6 --output campaigns.json
```

The JSON contains version information, per-seed results and summaries. Campaign files live in isolated temporary directories. Repeat a single case's seed across the suite with `--seed N --replicates 1`. Varying the worker count must leave the results unchanged. Freeze the seed range, budgets and analysis before interpreting outcomes. Use an independent range after changing the protocol.

## Design

Each market uses 16 warmup, 256 development and 128 holdout daily bars. The two budgets use the **same** paths and initial signals for each replicate. They are paired experiments. Do not pool them as independent observations. Each market family and replicate uses a separate random stream. All data, decisions and review fixtures are synthetic.

| Family | Construction and target |
| --- | --- |
| iid | Independent Gaussian simple returns with 1% daily standard deviation. No predictive signal. |
| drift | Same innovations plus 6 basis points per day. Assess excess growth over passive exposure. |
| ar | AR(1) with coefficient 0.6 and 1% innovation standard deviation. Candidate signals are independent of the process. |
| cluster | ARCH(1) log returns with conditional variance 0.00001 + 0.9 times the previous squared log return. Prices compound exponentially. The population mean log return and geometric growth target are zero. Arithmetic drift can be positive. |
| random_signal | Independent daily coin flips on an IID market, increasing turnover. |
| identical | Every candidate reproduces the benchmark. Any qualifying candidate fails the experiment. |
| weak_edge | Only the first signal predicts the following return, shifting its conditional mean by ±10 basis points. |
| lookahead | The feature contains the next return's sign and a future publication clock. Initialization must reject it. This tests declared availability, not hidden leakage. |

Except for the stated controls, independent random signs persist for eight bars. The passive benchmark holds one unit. Candidates trade two units long or stay flat, targeting comparable average quantity. Record this as a directional timing experiment. Realized exposures can differ. The fixture uses close fills, a 0.5 basis point fee, a 2× fee shock and no financing charges.

The harness runs the shipped campaign commands and engine with paired CAGR gates, two required fold wins and circular bootstrap blocks of 4 and 16 bars. The corrected tail is 0.05 divided by budget plus baseline. Of qualifying candidates, the largest development CAGR gain wins, with earlier trials breaking ties. Only a qualifying finalist reaches recheck, holdout, registry and promotion audit. The simulated reviewer grants subjective checks and requires positive excess holdout CAGR over the passive benchmark. Holdout CAGR must also clear zero. These are deliberately permissive test fixtures. Never use the fixture reviewer for real evidence.

## Reading the measures

- False discovery rate averages the false fraction among qualifying candidates per campaign, assigning zero to campaigns without discoveries. False selection and promotion rates count campaigns ending with a false winner, divided by all replicates.
- Selection and promotion power count recovery of the injected first variant in the weak-edge family. A different winner is a false discovery.
- Gain decay is the selected candidate's development excess CAGR minus its holdout excess CAGR, averaged only over selected campaigns. No selections give an undefined estimate.
- Reference coverage is a separate check of the same bootstrap implementation. Feed the simulated shocks as log returns against flat cash and compare a one-sided 95% lower bound to the known population growth target, exp(365.25 × mean log return) − 1. This measures marginal coverage before selection, separately by block size. It does not establish simultaneous coverage, coverage for selected trading strategies or adequate power.
- With 64 replicates, one observation changes a rate by 1.56 percentage points. Even zero observed events leaves a one-sided 95% binomial upper bound of about 4.6%. Increase the replicate count for precision. Report individual family results and investigate dependence sensitivity before making calibration claims.

## Initial calibration run at `3ea3ca7`

This historical run predates the switch from simple to log returns for the cluster family. New cluster counts can differ.

The command above used seeds 81000–81063 with Python 3.15.2, Naughty 0.16.13 from this checkout, NumPy 2.5.5 and Polars 2.2.0. Each count below is out of 64. The table separates selection from promotion. Coverage columns give counts for the marginal 95% reference check at block lengths 4 and 16. Here the five stochastic nulls gave the same coverage counts at both budgets.

| Market | Selected, budget 1 | Promoted, budget 1 | Selected, budget 4 | Promoted, budget 4 | Coverage, 4 bars | Coverage, 16 bars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | 1 | 1 | 0 | 0 | 60 | 58 |
| Positive drift | 2 | 1 | 3 | 2 | 62 | 62 |
| Autocorrelated | 0 | 0 | 1 | 0 | 59 | 60 |
| Volatility clustering | 1 | 0 | 0 | 0 | 61 | 59 |
| Daily random signals | 1 | 1 | 0 | 0 | 61 | 61 |
| Identical | 0 | 0 | 0 | 0 | 61 | 61 |
| Injected edge | 8 | 5 | 2 | 2 | 62 / 63 | 62 / 62 |

Both budgets rejected all 64 future-data fixtures before scoring. All selected weak-edge campaigns chose the injected signal. The two budgets produced promotion power of 7.8% and 3.1%. The higher budget had fewer discoveries of the same true signal under a tighter correction. These small counts do not establish a causal budget effect.

Across the five stochastic null families, 5/320 and 4/320 campaigns selected a false winner, respectively. Of those, 3 and 2 also cleared the fixture audit. The drift case at seed 81008 passed both budgets on the same market. At budget 4, the three drift selections lost an average of 5.59 percentage points of excess CAGR from development to holdout. The small number of selections makes this estimate noisy.

These results show low sensitivity to the injected effect and occasional false promotions. They do not establish universal error control. In particular, the weakest reference coverage was 58/64 (90.6%). Check additional seeds, longer series and varying dependence lengths before drawing conclusions about block choice. The JSON includes each selected trial ID, paired development and holdout gains, discovery counts, false discovery proportions and reference lower bounds.

## Historical coverage under dependence at `187ed66`

Run these separately from the engine experiments. Both use 256 observations and 2,000 draws per path. Each path supplies the same observations to all 15 method and length combinations. The first command reproduces the independent review design.

```sh
uv run python tests/research_coverage.py --seed 91200 --replicates 2000 --draws 2000 --rho 0 .6 --output coverage.json
uv run python tests/research_coverage.py --seed 97000 --replicates 400 --draws 2000 --rho .2 .4 .8 --output horizons.json
```

The previous automatic rule starts at the cube root of sample size. For returns and absolute deviations separately, sum absolute sample autocorrelations above 2/√n until two consecutive quiet lags or √n lags. Multiply the starting length by (1 + twice the larger sum) to the power 2/3, round and cap at a quarter of the sample. The campaign takes the largest estimate across both paths and their spread. The flat reference path here contributes only the starting length.

Each cell reports the empirical fraction of lower bounds covering zero, a marginal Wilson 95% interval across independent seeds and a warning flag. Flag coverage more than two percentage points below nominal when the upper endpoint is also below nominal. These are screening flags with no multiplicity correction. Use `--fail-on-flag` for a strict exit status after writing results. The current smoke suite exercises these methods. The frozen regression below checks statistical drift.

| Process | Method | 4 | 16 | 32 | 64 | Automatic |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IID | Circular | 94.65% | 94.25% | 92.50% | 90.10% | 94.65% |
| IID | Stationary | 94.60% | 93.65% | 91.40% | 88.85% | 94.50% |
| IID | Moving | 94.55% | 93.25% | 91.30% | 87.55% | 94.30% |
| AR(0.6) | Circular | 88.80% | 92.15% | 91.55% | 88.75% | 92.20% |
| AR(0.6) | Stationary | 89.80% | 91.40% | 90.45% | 87.95% | 91.65% |
| AR(0.6) | Moving | 89.15% | 92.05% | 90.75% | 87.00% | 92.10% |

The automatic median lengths were 6 and 14. All AR(0.6) cells were flagged. Longer blocks preserve more dependence but leave fewer independent blocks. Do not interpret any of these nominal levels as calibrated post-selection confidence.

An additional 400 paths per coefficient gave the following marginal coverage. At ρ = 0.8, even the automatic circular bound missed zero on 47 of 400 paths.

| AR coefficient | Median length | Circular 4 | Circular auto | Stationary auto | Moving auto |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 8 | 93.00% | 93.50% | 92.00% | 93.00% |
| 0.4 | 10 | 91.00% | 92.00% | 90.75% | 91.75% |
| 0.8 | 23 | 79.50% | 88.25% | 87.00% | 88.25% |

## Staged power and search experiments

```sh
uv run python tests/research_nulls.py --stage power --seed 94000 --replicates 16 --workers 6 --output power.json
uv run python tests/research_nulls.py --stage adaptive --seed 95000 --replicates 64 --budgets 4 --workers 4 --output adaptive.json
uv run python tests/research_nulls.py --stage sensitivity --seed 96000 --replicates 1 --workers 2 --output sensitivity.json
```

Each runner writes a sibling `.rows.jsonl` file and flushes individual outcomes. An experiment exception records its seed and error, remaining jobs continue and the runner exits unsuccessfully after saving the summary. Denominators for estimated rates count completed jobs. Inspect failure counts before interpreting results. Reuse a seed to replay the same design. Reserve independent seeds for confirmatory studies.

The power pilot fixes budget at one and holdout at 128 bars. Columns give the signed conditional daily return shift in basis points. Each cell shows **selections / promotions out of 16**. Zero is a null control. Cells reuse the same innovation and signal prefixes, with the holdout starting after each development window.

| Development bars | 0 | 2 | 5 | 10 | 20 | 40 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0/0 | 0/0 | 0/0 | 0/0 | 9/6 | 16/16 |
| 512 | 0/0 | 0/0 | 0/0 | 2/2 | 14/13 | 16/16 |
| 1,024 | 0/0 | 0/0 | 0/0 | 7/2 | 16/14 | 16/16 |
| 2,048 | 0/0 | 0/0 | 2/0 | 15/9 | 16/16 | 16/16 |

At 10 basis points the longer windows improved selection while promotion remained sensitive to the short holdout. One seed changes a cell by 6.25 percentage points. This pilot cannot establish a minimum sample size or an acceptable false discovery rate.

The adaptive null pairs fixed and feedback-driven searches on identical IID paths. At each step after the first, take the previous leader by development CAGR gain, reverse its signal if that gain was negative and randomly splice in a new signal in eight-bar runs. The log records the zero-based parent and sign. Only a finalist can open the synthetic holdout. Across 64 seeds, fixed search selected 1 and promoted 1. Adaptive search selected 2 and promoted 1. These sparse counts leave differences in risk unresolved.

The sensitivity stage changes one factor at a time. It exercises budgets 1/4/16/64, AR coefficients 0/0.2/0.4/0.6/0.8, persistence 1/5/20/60 bars and signal copying probabilities 0/0.5/0.9/0.99. Copy probability is the expected correlation to the first binary signal. Realized return correlations differ. Persistence uses the 10 bp effect. The other sweeps use null signals. One replicate checks execution only. Larger budgets also increase bootstrap draws to maintain tail resolution.

## Inference reliability and delayed dependence at cbba944

Use three distinct checks. Smoke tests verify numerical behavior and data handling. The frozen regression detects deterioration on common random numbers. Larger scientific runs estimate uncertainty on a disjoint seed range. Rerunning a range reproduces the same study and adds no independent evidence.

```sh
uv run --locked python tests/research_dependence.py --regression --output frozen.json
uv run --locked python tests/research_dependence.py --seed 200000 --replicates 5000 --output science.json
uv run --locked python tests/research_nulls.py --stage seasonal --seed 103000 --replicates 64 --budgets 1 --output seasonal.json
uv run --locked python tests/research_nulls.py --stage stopping --seed 95051 --replicates 13 --budgets 4 --output stopping.json
```

### Design

Take 256 log returns after 128 burn-in observations. Use zero-mean Gaussian innovations with 1% standard deviation, shared across each seed's four processes. The weekly process adds 0.8 times the return five bars earlier. Compare lower bounds on geometric growth against zero, using 2,000 draws and both 5% and 2.5% lower tails. The latter matches a budget-one comparison with its baseline at family alpha 0.05. Each method uses the same data. Report Wilson 95% intervals over independent seeds per cell. Treat method differences as paired. All bounds in the row log use per-bar log units. Percentile interpolation occurs in annualized CAGR units.

The length rule scans every lag through ceil(√n) plus any frozen `known_lags`. Estimate persistence using the larger absolute correlation mass above 2/√n from centered returns and their centered absolute deviations. Also flag individual correlations exceeding a two-sided Gaussian screening threshold with a 5% Bonferroni allowance across the two series and scanned lags within one profile. This approximation does not establish independence. Use the larger of the persistence rule and twice the longest flagged or declared lag, capped at a quarter of the sample. This retains room for at least four blocks for n ≥ 4. A cap, detected dependence, insufficient block length or very few blocks triggers a risk warning. The campaign considers baseline, candidate and spread. A human must document inference reliability in the robustness attestation even when no risk was detected.

The reference plug-in uses the [corrected Politis–White circular formula](https://arch.readthedocs.io/en/latest/bootstrap/generated/arch.bootstrap.optimal_block_length.html) with a flat-top kernel, a consecutive quiet-lag bandwidth search, integer rounding and a minimum of one. Block-t uses circular draws of sixteen 16-bar blocks, studentizes each draw with its block means and scales back with the original nonoverlapping block means. HAC uses a Bartlett kernel through lag 15 with a normal critical value. These sensitivity calculations apply to the reference mean log growth. They do not calibrate a ratio such as Sharpe or a selected strategy. The combined rule takes the smallest lower bound across 4, 16 and automatic blocks, corresponding to requiring all three gates.

### Frozen regression

Seeds 101000–101999 gave the following marginal 95% coverage percentages. Previous and current estimates use the same paths. The previous rule stopped after two quiet lags. On the weekly process, its median length was 8. The current median was 30 and all 1,000 paths had at least one flagged lag.

| Process | Previous auto | Current auto | Plug-in | Block-t | HAC | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | 93.5 | 93.7 | 94.3 | 94.2 | 93.2 | 94.6 |
| AR(1) 0.6 | 91.4 | 91.4 | 90.1 | 93.2 | 91.6 | 91.5 |
| AR(1) 0.8 | 89.3 | 89.1 | 88.3 | 90.9 | 89.1 | 89.7 |
| Lag 5, 0.8 | 73.3 | 79.5 | 78.4 | 78.6 | 75.6 | 79.5 |

At 97.5% nominal confidence, lag-five coverage increased from 76.4% to 83.9%. Combining all three bounds gave 84.0%. Every dependent process triggered the automatic coverage warning at both levels.

The PR regression fails on incomplete paths, a loss exceeding five covered paths per 1,000 relative to either frozen comparison, IID shortfall exceeding two percentage points, or a weekly detection count below 990 or median length below 25. These fixed-seed tolerances guard implementation drift. Separately, emit an absolute undercoverage warning when coverage misses nominal by more than two points and its Wilson upper limit is below nominal. A passing regression can still have serious absolute undercoverage. Monthly and manual runs retain per-seed records and summaries for coverage, power, delayed dependence and adaptive stopping.

### Independent coverage check

Seeds 200000–204999 supplied 5,000 paths per process with no failed replicates. The automatic rule missed both targets for every process. The IID shortfall was smaller than the two-point warning threshold. The table gives percentages and a Wilson interval for automatic coverage at the 95% target.

| Process | 4 bars | 16 bars | Automatic | 95% interval | Automatic at 97.5% nominal |
| --- | ---: | ---: | ---: | ---: | ---: |
| IID | 94.56 | 93.80 | 94.26 | 93.58–94.87 | 96.98 |
| AR(1) 0.6 | 89.36 | 92.46 | 92.16 | 91.38–92.87 | 95.12 |
| AR(1) 0.8 | 83.00 | 90.42 | 90.80 | 89.97–91.57 | 93.66 |
| Lag 5, 0.8 | 71.48 | 79.56 | 82.90 | 81.83–83.92 | 86.64 |

The scan flagged at least one lag on every dependent path and 187 of 5,000 IID paths. Detection alone does not correct confidence bounds. Do not infer an effective posterior confidence level for a real strategy from these cells.

### Campaign checks

In 64 independent lag-five campaigns at budget one, all 64 comparisons flagged undercoverage risk. None selected or promoted a winner. The Wilson 95% interval for false promotion spans 0% to 5.7%. This experiment uses the engine, independent signal signs, a declared five-bar lag, the extra automatic block gate and the same favorable synthetic review fixture used above. Its denominator counts campaigns, separately from reference coverage.

The stopping stage compares adaptive searches that exhaust the reserved budget with paired searches that stop at the first qualifying development result. The full budget still determines the tail correction. The log records attempted candidates and parent choices. Seeds 95051–95063 were deliberately chosen to replay previously observed successes and exercise early stopping. They provide a functional check only. At 95063 early stopping selected T001 after one attempt while exhaustive search selected T003 after four. The scheduled sample uses separate seeds to estimate rates.

## Seasonal reliability and structural breaks after cbba944

Reproduce the independent checks with the locked environment. The campaign
fixtures explicitly override uncalibrated inference to measure the behavior
of the other gates. The synthetic reviewer never sees the injected regime.
Keep these promotion rates separate from marginal reference coverage.

```sh
uv run --locked python tests/research_dependence.py --seed 410000 --replicates 2000 --output reference.json
uv run --locked python tests/research_nulls.py --stage breaks --seed 420000 --replicates 32 --budgets 1 --output breaks.json
uv run --locked python tests/research_nulls.py --stage seasonal --seed 430000 --replicates 32 --budgets 1 --output seasonal.json
uv run --locked python tests/research_nulls.py --stage stopping --seed 440000 --replicates 32 --budgets 4 --output stopping.json
```

### Detecting a seasonal lag and measuring coverage

The warning scan now checks through twice ceil(√n) and declared lags.
The sensitivity length retains the original shorter scan, its own threshold
and the declared lags. This separates warnings from the resampling rule.
At n = 256 the warning scan includes 21. A monthly AR process with coefficient
0.8 uses 21 independent stationary chains with 1% innovation standard deviation.
The Gaussian oracle uses the exact variance of the sample mean. For lag L,
coefficient ρ and innovation variance σ² it is

```text
σ² [n + 2 Σ (n − jL) ρ^j] / [(1 − ρ²) n²],   1 ≤ j ≤ floor((n − 1)/L).
```

The monthly standard error is 0.00253783. The oracle knows the generator.
It is a simulation check and cannot supply a real strategy's standard error.

| Process | Injected lag detected | Auto 95% | Wilson 95% interval | Auto 97.5% |
| --- | ---: | ---: | ---: | ---: |
| IID | 2.9% false flags | 95.55% | 94.56–96.37% | 97.60% |
| AR(1) 0.6 | 100% | 93.00% | 91.80–94.04% | 95.55% |
| AR(1) 0.8 | 100% | 91.55% | 90.25–92.69% | 94.15% |
| Lag 5, 0.8 | 100% | 82.60% | 80.88–84.20% | 86.65% |
| Lag 21, 0.8 | 100% | 71.45% | 69.43–73.39% | 75.05% |

All dependent paths triggered their true lag. Conditional coverage therefore
equals the unconditional result on those paths. Declaring lag 21 gave 71.10%
and 74.10% coverage. The oracle gave 95.45% and 97.35%. The monthly
automatic estimate and the declared variant both show insufficient evidence.

CI requires at least 990 of 1,000 true-lag detections per dependent process,
at most 40 IID paths with any detection, at least 98% detection of each
weekly harmonic at lags 10 and 15, and a median last weekly flag of at
least 15. The last flag is a screening horizon and can include noise.
Removing lag five from the frozen weekly records leaves 1,000 paths with
other flags and fails the injected-lag check. Frozen monthly coverage was
698/732 hits at the two levels, 706/728 for declared lag and 944/972 for
the oracle. CI guards both bootstrap series against losses over five hits
and checks the oracle against a two-point absolute shortfall.

For campaign use, see the [frozen calibration policy](../src/naughty/_templates/skill/naughty/assets/research/program.md).
It simulates the prespecified zero-log-growth null with 1% marginal log
standard deviation, uses the campaign bootstrap seed on every path and
checks the minimum bound across required lengths at the corrected tail.
This differs from the paired research table, which varies the bootstrap
seed with each path. It never imports a row from this table as campaign evidence.

### Paired change-point pilot

Each cell uses the same 32 price innovations and signals with 20 bp conditional
return shifts. The signal disappears after 128 development bars, reverses
at the first holdout return, persists through tripled innovation volatility
from bar 129 onward, or switches on and off in 64-bar runs. Each quarter
below is a 64-bar development fold. Gains are average net CAGR differences
against passive in percentage points for T001, including rejected trials.
Annualizing short windows amplifies variation.

| Regime | Four development fold gains | Selected | Beat passive in holdout | Promoted |
| --- | --- | ---: | ---: | ---: |
| Stable | 7.81, 7.54, 8.15, 6.85 | 17 | 17 | 16 |
| Disappearing | 7.81, 7.54, 0.61, −0.53 | 5 | 3 | 2 |
| Reversing | 7.81, 7.54, 8.15, 6.85 | 17 | 0 | 0 |
| Volatility jump | 7.81, 7.54, 10.39, 6.05 | 3 | 3 | 2 |
| Intermittent | 7.81, −0.02, 8.23, −0.53 | 6 | 6 | 5 |

T001 carries development signal in every regime. Promotions in the
disappearing and reversing cases count as false because the positive edge
is gone at holdout. Two false promotions after disappearance give 6.25%
with a Wilson 95% interval of 1.73–20.15%. The observed volatility ratio
in the jump case had median 2.96. These pilot results leave substantial
uncertainty. The changing regime is diagnostic information only.

At budget one the seasonal campaigns selected one of 32 under each null,
promoting one weekly and zero monthly. At budget four both adaptive searches
selected one of 32 and promoted zero. Stopping at first qualification used
3.90625 attempts on average against four for exhaustive search. The budget
correction stays fixed. These paired operating characteristics do not
establish valid post-selection confidence bounds.

### Campaign calibration policy check

A separate 1,000-path check per null used seed 450000, 256 daily bars,
duration 256/365.25 years, circular blocks 4 and 16 plus the automatic
length, the generating lag in `known_lags`, 2,000 draws with bootstrap seed
42 and a 2.5% lower tail. The 95.5% floor follows from a 97.5% target.
IID with lag 1 covered 973 paths (Wilson interval 96.10–98.14%) and cleared
the floor. At coefficient 0.8, lag 5 covered 865 (84.24–88.48%) and lag
21 covered 796 (76.99–81.98%). Both seasonal cells yielded
`insufficient_evidence`. The raw counts measure the frozen reference
rule before selection. Each campaign must justify its own null choice.

### Persistence replay

Run `python tests/research_nulls.py --stage breaks --seed 530000 --replicates 16 --budgets 1 4 --workers 3 --output breaks.json`.
All 160 synthetic campaigns completed. These are paired seeds across cells.
The change column measures the first candidate's second-half minus first-half
mean excess net return per bar against passive, including failed selections.
It is the same at both budgets because the first candidate is shared.

| Regime | Mean change (bps) | Selected / promoted at budget 1 | Selected / promoted at budget 4 |
|---|---:|---:|---:|
| Stable | −0.19 | 8 / 8 | 5 / 5 |
| Disappearing | −2.10 | 1 / 0 | 1 / 0 |
| Reversing | −0.19 | 8 / 0 | 5 / 0 |
| Volatility shock | −0.36 | 2 / 2 | 1 / 1 |
| Intermittent | −0.14 | 2 / 2 | 1 / 1 |

Reversal starts in holdout, so the development diagnostics match the stable
case. No persistence statistic enters selection. Sixteen seeds per cell
cannot establish false promotion rates or validate a rejection threshold.

### Midpoint uncertainty under a constant edge

Run `python tests/research_persistence.py --seed 620000 --replicates 2000 --output persistence.json`.
Each of three stationary Gaussian nulls uses 256 bars, 1% innovation SD
and a 48-bar Bartlett span, giving only 2.67 spans per half. Innovations
are paired across markets. The exact standard error uses the covariance
of the two halves, including their cross-covariance. A false alarm means
the absolute change exceeds the multiplier times the reported HAC error.

| Process | Exact SE (bps) | Mean HAC SE (bps) | False alarms at 1.96 | Fitted multiplier | Test false alarms (95% Wilson interval) |
|---|---:|---:|---:|---:|---:|
| IID | 12.50 | 10.06 | 15.05% | 2.857 | 4.55% (3.72–5.55%) |
| AR(1), ρ = 0.8 | 60.85 | 44.94 | 18.50% | 3.314 | 4.30% (3.50–5.28%) |
| AR(21), ρ = 0.8 | 31.69 | 13.90 | 43.50% | 4.896 | 4.75% (3.90–5.77%) |

Within each market, seeds 620000–621999 fit the order statistic at
rank ceil(0.95 × 2001) of absolute standardized changes. Seeds
622000–623999 measure both alarm rates. Intervals condition on that
training run. These multipliers are specific to the simulated law,
sample size and span. They never enter the campaign. The campaign's
optional log-growth reference uses a different generator with fixed
marginal volatility and measures midpoint coverage separately.

### Lucky holdout regression

Run `python tests/research_nulls.py --stage breaks --seed 610000 --replicates 6 --budgets 1 --output breaks.json`.
All 30 synthetic campaigns completed. Seed 610002 with a disappearing
edge returned a development CAGR advantage of 7.68 percentage points,
a holdout advantage of 10.37 points and a recent change of −1.39 bps
per bar. The permissive fixture promoted it. The suite records that as a
false promotion because the injected signal had ceased. This regression
checks the known counterexample and its classification. Six paths per
regime give little precision for estimating error rates.
