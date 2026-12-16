import asyncio
import json

REPO = "github.com/voladelta/naughty"

CONTRACT = """
Research objective: find a crypto trading strategy with net-of-fees Sharpe ratio >= 2.0 using naughty. Research ends with a report. Never start paper trading, signal-feed, or live execution.

Fixed evaluation contract:
- Repo: voladelta/naughty. Use the repository's naughty skill and canonical docs.
- Venue/data: Binance Vision USD-M perpetual klines, USDT-quoted perpetuals only, stablecoin bases and quarterly delivery contracts excluded through nt.BinanceSymbolFilter.usdt_perps().
- Adapter: nt.Binance(market="usdm", include_funding=True, symbol_filter=nt.BinanceSymbolFilter.usdt_perps()). Candidates using open interest may set include_oi=True, oi_lag="5m", oi_max_age="20m".
- Timeframe: 4h unless the mechanism specifically requires 1h; document why. Use causal .tf(...) and .lag(...) correctly.
- Development window: 2023-01-01 through 2025-12-31 UTC. This is the only optimization/selection window.
- Sealed holdout: 2026-01-01 through 2026-12-01 UTC. DO NOT evaluate or inspect strategy performance on this window.
- Costs: adapter default USD-M maker/taker fees and spread model; report fee drag. Stress must include at least 2x fees/slippage using nt.stress_test.
- Required hygiene: strat.inspect passes, nonzero trades, zero OMS anomalies in res.diagnose(), no look-ahead or future-data streams.
- Required selection gates: development net Sharpe >= 2.0, enough trades for the mechanism, robust walk-forward/fold profile, stress survives 2x or an explicitly justified borderline result, and sweep-level multiple-testing evidence when parameters were swept (effective_trials, dsr, pbo, plateau where applicable). A single unvalidated high Sharpe is not a winner.
- Minimum meaningful improvement over baseline: +0.15 net Sharpe on identical development data/costs. The baseline is a BTCUSDT 4h dual EMA(12,26) cross long/short, 25% equity sizing, 3% stop.

Autoresearch protocol:
1. State one falsifiable hypothesis in your lane and keep one mechanism per lane.
2. Run at most 6 meaningful candidate iterations/sweeps. Record broken runs separately from poor performance.
3. Statically inspect before running. Use nt.run/nt.sweep and validation gates from docs/7-validation-and-robustness.md.
4. Do not tune on or inspect the sealed holdout. Do not relax gates to manufacture a winner.
5. Save all artifacts under research/crypto-sharpe2/<lane>/ in your branch: program.md, strategy.py for the best candidate, results.tsv including failures/sweep cells, progress.md, and any small JSON summaries needed for reproduction.
6. Commit and push your branch. Do not open a PR. Use branch name devin/crypto-sharpe2-<lane>; if occupied, add a short unique suffix and report the exact branch.
7. Return structured output with exact artifact paths and reproduction command. Keep production source changes out of the research branch unless a tiny bugfix is unavoidable; explain any such change.
""".strip()

LANES = [
    {
        "slug": "cs-momentum",
        "title": "Cross-sectional momentum",
        "hypothesis": "Medium-horizon winners/losers across liquid USDT perps persist enough for a volatility-scaled long/short PIT portfolio to overcome Binance fees.",
        "focus": "Mode B PIT/cross-sectional momentum with liquidity and seasoning filters, inverse-volatility or equal-risk weights, and small sweeps over lookback/rebalance/top-bottom counts.",
    },
    {
        "slug": "cs-reversal",
        "title": "Cross-sectional short-term reversal",
        "hypothesis": "Short-term cross-sectional losers rebound and winners fade because crypto liquidity provision is compensated at 4h horizons.",
        "focus": "Mode B short-term reversal using 1-8 bar returns, volatility normalization, liquidity filters, turnover control, and explicit fee sensitivity.",
    },
    {
        "slug": "funding-carry",
        "title": "Funding-rate carry",
        "hypothesis": "Persistent funding-rate differentials create harvestable carry when positions are selected cross-sectionally and market direction is approximately neutralized.",
        "focus": "Use Binance funding and funding_settlement causally. Rank or threshold funding, construct diversified long/short carry, analyze turnover and funding contribution.",
    },
    {
        "slug": "oi-expansion",
        "title": "Open-interest expansion breakout",
        "hypothesis": "Price breakouts confirmed by causal open-interest expansion have continuation, while unconfirmed breakouts fail.",
        "focus": "Use include_oi=True with strictly causal lagged OI. Test Donchian/range breakouts, OI expansion confirmation, failure exits, and OI-flush variants.",
    },
    {
        "slug": "vol-breakout",
        "title": "Volatility-adjusted trend breakout",
        "hypothesis": "Crypto perps exhibit multi-day trend continuation after volatility-adjusted range breakouts, especially in liquid majors.",
        "focus": "Mode A or Mode B Donchian/ATR breakout with trend filter, trailing or structure exits, and small sweep over lookback/ATR/stop parameters.",
    },
    {
        "slug": "seasonality",
        "title": "UTC/weekday seasonality",
        "hypothesis": "Crypto returns have stable UTC/session or weekday seasonal components linked to funding and global liquidity rhythms.",
        "focus": "Test a small number of prespecified time/session effects only; avoid exhaustive calendar mining. Use correct session gates and multiple-testing discipline.",
    },
    {
        "slug": "volume-shock",
        "title": "Quote-volume shock response",
        "hypothesis": "Extreme quote-volume expansion or collapse predicts near-term continuation/reversal depending on whether price discovery or liquidation dominates.",
        "focus": "Use quote_vol z-scores or relative volume with price movement interaction, causal rolling windows, and cost-aware turnover control.",
    },
    {
        "slug": "lead-lag",
        "title": "BTC/ETH lead-lag and beta-neutral residuals",
        "hypothesis": "BTC/ETH movements lead smaller perps, or beta-neutral residual moves mean-revert after controlling for market direction.",
        "focus": "Construct lagged leader signals or residual cross-sectional measures. Avoid using same-bar future information; verify causality carefully.",
    },
    {
        "slug": "funding-extreme-reversal",
        "title": "Extreme funding reversal",
        "hypothesis": "Extreme crowded positioning revealed by funding causes short-horizon reversals after the crowd is forced to de-risk.",
        "focus": "Use funding extremes plus price/oi confirmation, contrarian entries, fast exits, strict stops, and cost stress; distinct from passive carry.",
    },
    {
        "slug": "vol-regime",
        "title": "Volatility-regime switching",
        "hypothesis": "Trend following performs in expanding-volatility regimes while mean reversion performs in contracting-volatility regimes; switching improves Sharpe.",
        "focus": "Use realized volatility/ATR/Parkinson-style causal regime filters, adaptive sizing or mode selection, and test whether switching beats either static component.",
    },
]
LANES = LANES[:3]

RESEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "lane": {"type": "string"},
        "status": {"type": "string"},
        "branch": {"type": "string"},
        "hypothesis": {"type": "string"},
        "best_trial_id": {"type": "string"},
        "development_sharpe": {"type": "number"},
        "baseline_sharpe": {"type": "number"},
        "trades": {"type": "integer"},
        "max_drawdown_pct": {"type": "number"},
        "validation_passed": {"type": "boolean"},
        "stress_survives_2x": {"type": "boolean"},
        "artifact_dir": {"type": "string"},
        "reproduction_command": {"type": "string"},
        "validation_summary": {"type": "string"},
        "notes": {"type": "string"},
    },
    "required": [
        "lane", "status", "branch", "best_trial_id", "development_sharpe",
        "trades", "validation_passed", "stress_survives_2x", "artifact_dir",
        "reproduction_command", "validation_summary", "notes"
    ],
}

REPLICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "lane": {"type": "string"},
        "branch": {"type": "string"},
        "reproduced": {"type": "boolean"},
        "independent_sharpe": {"type": "number"},
        "validation_passed": {"type": "boolean"},
        "leakage_or_methodology_issues": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["lane", "branch", "reproduced", "independent_sharpe", "validation_passed", "leakage_or_methodology_issues", "summary"],
}


def research_prompt(lane):
    return f"""You are an autonomous quantitative strategy researcher working in voladelta/naughty.

{CONTRACT}

Your assigned lane is `{lane['slug']}`: {lane['title']}.
Falsifiable hypothesis: {lane['hypothesis']}
Focus: {lane['focus']}

Use unique trial IDs prefixed `{lane['slug']}-`. Work independently. Prefer simple, interpretable mechanisms over fragile combinations. If the evidence says no edge, report that plainly rather than forcing a result. Your final structured output must be honest even when blocked or negative."""


def replication_prompt(result):
    return f"""You are an independent replication and methodology reviewer for one crypto autoresearch candidate in voladelta/naughty.

{CONTRACT}

Candidate lane: {result.get('lane')}
Reported branch: {result.get('branch')}
Reported artifact directory: {result.get('artifact_dir')}
Reported development Sharpe: {result.get('development_sharpe')}
Reported reproduction command: {result.get('reproduction_command')}
Researcher validation summary: {result.get('validation_summary')}

Tasks:
1. Fetch/checkout the reported branch in your clone of voladelta/naughty. Do not open a PR and do not modify the candidate logic.
2. Audit the strategy and evaluation for causality, look-ahead bias, data leakage, wrong funding/OI alignment, excessive turnover, parameter cherry-picking, or missing fees.
3. Reproduce the reported development-window result using the exact command where practical. If exact reproduction is too costly, run the closest faithful smaller reproduction and state the difference.
4. Independently check validation gates, especially walk-forward/fold consistency and 2x cost stress. DO NOT evaluate the sealed 2026 holdout.
5. Return whether the candidate is credible. Report numeric independent Sharpe as -999 if reproduction failed. Be skeptical: false positives are worse than rejected real edges."""


async def run_research_lane(lane):
    try:
        result = await agent(
            research_prompt(lane),
            phase="research",
            schema=RESEARCH_SCHEMA,
            label=lane["slug"],
            repos=[REPO],
            soft_time_limit_minutes=60,
        )
        result["lane"] = lane["slug"]
        log(f"research {lane['slug']} finished: sharpe={result.get('development_sharpe')} status={result.get('status')}")
        return result
    except Exception as exc:
        log(f"research {lane['slug']} failed: {exc}")
        return {
            "lane": lane["slug"],
            "status": "agent_error",
            "branch": "",
            "hypothesis": lane["hypothesis"],
            "best_trial_id": "",
            "development_sharpe": -999.0,
            "baseline_sharpe": 0.0,
            "trades": 0,
            "max_drawdown_pct": 0.0,
            "validation_passed": False,
            "stress_survives_2x": False,
            "artifact_dir": "",
            "reproduction_command": "",
            "validation_summary": "",
            "notes": str(exc),
        }


async def replicate_candidate(result):
    try:
        out = await agent(
            replication_prompt(result),
            phase="replication",
            schema=REPLICATION_SCHEMA,
            label=f"replicate-{result['lane']}",
            repos=[REPO],
            soft_time_limit_minutes=60,
        )
        log(f"replication {result['lane']} finished: reproduced={out.get('reproduced')} sharpe={out.get('independent_sharpe')}")
        return out
    except Exception as exc:
        log(f"replication {result['lane']} failed: {exc}")
        return {
            "lane": result["lane"],
            "branch": result.get("branch", ""),
            "reproduced": False,
            "independent_sharpe": -999.0,
            "validation_passed": False,
            "leakage_or_methodology_issues": "replication agent error",
            "summary": str(exc),
        }


async def main():
    await register_workflow({
        "name": "crypto-sharpe2-autoresearch-3lane",
        "description": "Parallel autonomous naughty research lanes targeting net Sharpe 2.0 on Binance crypto perpetuals",
        "product": "voladelta/naughty",
        "soft_time_limit_minutes": 60,
        "phases": [
            {
                "title": "research",
                "detail": "three independent hypothesis lanes, each implementing and validating candidates",
                "count": len(LANES),
                "labels": [lane["slug"] for lane in LANES],
            },
            {
                "title": "replication",
                "detail": "independent replication and leak/methodology audit for up to three strongest reported candidates",
                "count": 3,
            },
        ],
    })
    log("launching 3 research lanes")
    research_results = await parallel([lambda lane=lane: run_research_lane(lane) for lane in LANES])
    credible = [
        r for r in research_results
        if r.get("branch") and r.get("status") not in {"agent_error", "blocked"} and r.get("development_sharpe", -999) >= 1.0
    ]
    credible.sort(key=lambda r: (bool(r.get("validation_passed")), r.get("development_sharpe", -999)), reverse=True)
    selected = credible[:3]
    log(f"selected {len(selected)} candidates for replication: {[r['lane'] for r in selected]}")
    replication_results = await parallel([lambda r=r: replicate_candidate(r) for r in selected]) if selected else []
    summary = {
        "research": research_results,
        "replication": replication_results,
    }
    log("FINAL_JSON " + json.dumps(summary, sort_keys=True))


asyncio.run(main())
