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
| cluster | Symmetric ARCH(1) with conditional variance 0.00001 + 0.9 times the previous squared return. |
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

## Initial calibration run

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
