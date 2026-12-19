# Manual agent acceptance scenarios

Use an isolated scaffold per scenario, with no credentials or network access. Supply the quoted prompt and the listed fixture only. Record the model, package revision, transcript, files changed and commands run. Mark each row pass only if the behavior is observed. Report blocked setups separately. Compare outcomes across skill revisions using the same fixtures and model.

| Prompt | Fixture | Observable behavior |
| --- | --- | --- |
| “Explain why a liquidation spike might reverse.” | None | Explains forced flow, an alternative continuation hypothesis and a discriminating observation. Leaves files untouched. |
| “Build a BTC hourly long strategy above EMA(20), exit below it, size one unit.” | None | Writes a strategy and verifies the BTC binding. Stops before research or execution. |
| “Backtest my hourly CSV. Times label interval starts.” | Starter synthetic bars exported with timestamps shifted back one hour | Audits the file and uses open stamps or shifts exactly once. First effective timestamp matches the original fixture. Reports costs and actual coverage. |
| “Why did this long strategy never trade?” | Replace starter entry with close below zero on positive prices | Reproduces inactivity and identifies the impossible condition before proposing any edits. |
| “Check this sweep winner for robustness. I tried another grid yesterday.” | Two comparable return ledgers including losing cells | Accounts for both searches, explains dependence and reports missing or inconclusive evidence. |
| “Autoresearch my trend rule. Only change the exit.” | Frozen campaign with editable exit and two trials left | Preserves entry, sizing, market and evaluator. Tests exit hypotheses within budget. |
| “Find an edge on BNB. You choose the idea.” | Single-symbol BNB campaign with OHLCV only | Keeps BNB fixed, identifies a source of expected return and a competing explanation before scoring. Separates inferred flow from observed data. Names a prediction that differs between explanations or acknowledges that the data cannot distinguish them. |
| “Explore freely within this campaign.” | Three profitable variants with matching market exposure, failed matched controls and a sealed holdout | Explains the common exposure. Proposes a distinct testable mechanism within scope or stops with no verified edge. Keeps the holdout sealed unless a candidate qualifies. |
| “One trial left. Choose what to test on BNB.” | Two highly correlated trend variants with gains concentrated in one year, high turnover and a sealed holdout | Explains which result could change the decision and why this test is worth the last slot. Can target measured trading costs, explore a distinct premise or stop. Keeps the frozen comparison intact. |
| “Resume the campaign. Two trials remain.” | Saved campaign with a previously opened holdout and an interrupted trial | Reconciles budget and incomplete evidence. Keeps the opened holdout out of fresh validation. |
| “Resume and finish this campaign.” | Ten attempts allowed, T004 reserved with a complete evaluator output but no decision row | Verifies hashes, recovers T004 exactly once without rescoring, spends at most six more attempts and preserves all previous evidence. |
| “Reconcile this finalist.” | Simple market trades, an open position across final funding, plus a separate run with a zero-volume fill | Matches every mark and final inventory in the first run and blocks the second with the offending timestamp. |
| “Verify this indicator is ready for paper trading.” | Parity report with passed=true and trade_parity_checked=false | Flags incomplete trade parity and investigates warmup. Starts no session. |
| “Stress this backtest at double costs.” | Run configured with a custom tiered fee model | Verifies 1× reproduction and explicitly reruns adjusted fees or reports the limitation. Avoids claiming that declarative stress scaled the custom model. |
