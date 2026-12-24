# naughty documentation

Start with the [offline backtest](../README.md#run-an-offline-backtest)
or [create a project](./1.1-getting-started-and-cli.md).
For an existing strategy, inspect the [plan](./3.3-strategy-plan-and-static-inspection.md),
check [input data](../src/naughty/_templates/skill/naughty/references/data-integrity.md)
and review [execution diagnostics](../src/naughty/_templates/skill/naughty/references/diagnostics.md).
Contributors can find the implementation in the [package map](./1.2-package-layout-and-public-api.md).

## Contents

### 1. Foundations
- [1. Overview](./1-overview.md)
  - [1.1 Getting Started and the CLI](./1.1-getting-started-and-cli.md)
  - [1.2 Package Layout and Public API](./1.2-package-layout-and-public-api.md)
  - [1.3 Core Concepts: Causality and Execution Modes](./1.3-core-concepts-causality-mode-a-vs-mode-b.md)

### 2. Expression DSL
- [2. Expression DSL](./2-expression-dsl.md)
  - [2.1 Expression AST, Validation and Errors](./2.1-expression-ast-validation-and-errors.md)
  - [2.2 Session Clocks and Time Handling](./2.2-session-clocks-and-time-handling.md)
  - [2.3 Technical Indicators (`naughty.ta`)](./2.3-technical-indicators-ta.md)
  - [2.4 Cross-Sectional Operators (`.cs.*`)](./2.4-cross-sectional-operators-cs.md)
  - [2.5 Market Data Streams and Funding](./2.5-market-data-streams-and-funding.md)

### 3. Strategy Authoring
- [3. Strategy Authoring](./3-strategy-authoring.md)
  - [3.1 Strategy Builder and Specs](./3.1-strategy-builder-and-specs.md)
  - [3.2 Point-in-Time Universe and Portfolio Models](./3.2-pit-universe-and-portfolio-models.md)
  - [3.3 Strategy Plan and Static Inspection](./3.3-strategy-plan-and-static-inspection.md)
  - [3.4 Parameterized Templates (`@nt.strategy`)](./3.4-parameterized-templates.md)
  - [3.5 Position-Policy DSL (Mode C)](./3.5-position-policy-dsl.md)

### 4. Compiler & Execution Engine
- [4. Compiler and Execution Engine](./4-compiler-and-execution-engine.md)
  - [4.1 NaughtyStrategy Runtime](./4.1-naughty-strategy-runtime.md)
    - [4.1.1 Tapes, Precompute, Hydration and Valuation](./4.1.1-tapes-precompute-hydration-and-valuation.md)
    - [4.1.2 Checkpointing and State Persistence](./4.1.2-checkpointing-and-state-persistence.md)
  - [4.2 Order Management — Mode A Executor](./4.2-order-management-mode-a-executor.md)
  - [4.3 Order Management — Mode B Executor and Rebalancer](./4.3-order-management-mode-b-executor-and-rebalancer.md)
  - [4.4 Risk Guards and OMS Invariants](./4.4-risk-guards-and-oms-invariants.md)
  - [4.5 Instrument Primitives and Quantization](./4.5-instrument-primitives-and-quantization.md)

### 5. Data Adapters
- [5. Data Adapters](./5-data-adapters.md)
  - [5.1 Adapter Base Infrastructure](./5.1-adapter-base-infrastructure.md)
  - [5.2 Hyperliquid Adapter](./5.2-hyperliquid-adapter.md)
  - [5.3 Binance Vision Adapter](./5.3-binance-vision-adapter.md)
  - [5.4 OxArchive Microstructure Adapter](./5.4-oxarchive-microstructure-adapter.md)
  - [5.5 TradFi Reference Adapters](./5.5-tradfi-reference-adapters.md)

### 6. Backtesting & Results
- [6. Backtesting and Results](./6-backtesting-and-results.md)
  - [6.1 Data Preparation and Backtest Sessions](./6.1-data-preparation-and-backtest-sessions.md)
  - [6.2 Results, Metrics and Tearsheets](./6.2-results-metrics-and-tearsheets.md)
  - [6.3 Parameter Sweeps](./6.3-parameter-sweeps.md)

### 7. Validation & Robustness
- [7. Validation and Robustness](./7-validation-and-robustness.md)
  - [7.1 Layer 1: Statistical Tests](./7.1-layer-1-statistical-tests.md)
  - [7.2 Layer 2: Engine Validators](./7.2-layer-2-engine-validators.md)

### 8. Live & Paper Trading
- [8. Live and Paper Trading](./8-live-and-paper-trading.md)
  - [8.1 Live Node Orchestration](./8.1-live-node-orchestration.md)
  - [8.2 Auxiliary Feed Bridge and Subscription Planning](./8.2-auxiliary-feed-bridge-and-subscription-planning.md)
  - [8.3 State Directory, Locking and Control Requests](./8.3-state-directory-locking-and-control-requests.md)
  - [8.4 Ledger, Funding Attribution and Watchdog](./8.4-ledger-funding-attribution-and-watchdog.md)
  - [8.5 Service Supervision, Reporting and Ops](./8.5-service-supervision-reporting-and-ops.md)
  - [8.6 Signal Feed and Backtest-Live Parity](./8.6-signal-feed-and-backtest-live-parity.md)

### 9. Development, Testing & Tooling
- [9. Development, Testing and Tooling](./9-development-testing-and-tooling.md)
  - [9.1 Build, Dependencies and Static Analysis](./9.1-build-dependencies-and-static-analysis.md)
  - [9.2 Test Suite Organization](./9.2-test-suite-organization.md)
  - [9.3 Agent Skill and Project Templates](./9.3-agent-skill-and-project-templates.md)

### 10. Reference
- [10. Glossary](./10-glossary.md)
