from typing import Annotated, Any, Mapping

import numpy as np

import naughty as nt
from naughty.portfolio import PortfolioContext
from naughty.ta import close

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
    "DOGEUSDT", "SOLUSDT", "DOTUSDT", "LTCUSDT", "TRXUSDT",
    "AVAXUSDT", "LINKUSDT", "ATOMUSDT", "ETCUSDT", "XLMUSDT",
    "UNIUSDT", "ALGOUSDT", "VETUSDT", "FILUSDT", "ICPUSDT",
]

DAY_NS = 24 * 60 * 60 * 1_000_000_000
MONDAY_EPOCH_NS = 4 * DAY_NS


def adapter() -> nt.Binance:
    return nt.Binance(
        market="usdm",
        include_funding=True,
        symbol_filter=nt.BinanceSymbolFilter.usdt_perps(),
    )


def _finite_symbols(values: Mapping[str, float], ctx: PortfolioContext) -> list[str]:
    return [
        sym
        for sym, value in values.items()
        if np.isfinite(value) and ctx.active_mask.get(sym, False)
    ]


def _winsorize(values: dict[str, float], p: float = 0.05) -> dict[str, float]:
    if len(values) < 2:
        return dict(values)
    keys = list(values)
    arr = np.array([values[k] for k in keys], dtype=float)
    lo, hi = np.quantile(arr, [p, 1.0 - p])
    return {k: float(np.clip(v, lo, hi)) for k, v in values.items()}


def _scale_signed(values: Mapping[str, float], gross: float, max_abs: float) -> dict[str, float]:
    keys = list(values)
    if not keys:
        return {}
    arr = np.array([values[k] for k in keys], dtype=float)
    l1 = float(np.abs(arr).sum())
    if not np.isfinite(l1) or l1 <= 0.0:
        return {}
    arr = arr * (gross / l1)
    for _ in range(20):
        over = np.abs(arr) > max_abs * (1.0 + 1e-12)
        if not bool(over.any()):
            break
        arr[over] = np.sign(arr[over]) * max_abs
        free = ~over
        if not bool(free.any()):
            break
        deficit = gross - float(np.abs(arr).sum())
        if abs(deficit) <= 1e-12:
            break
        denom = float(np.abs(arr[free]).sum())
        if denom <= 0.0:
            break
        arr[free] *= max(0.0, 1.0 + deficit / denom)
    arr[np.abs(arr) > max_abs] = np.sign(arr[np.abs(arr) > max_abs]) * max_abs
    return {k: float(v) for k, v in zip(keys, arr, strict=True) if v != 0.0}


def _top_bottom(
    values: Mapping[str, float], *, n: int, gross: float, max_abs: float
) -> dict[str, float]:
    keys = sorted(values, key=lambda k: (values[k], k))
    if len(keys) < n * 2:
        return {}
    short_keys = keys[:n]
    long_keys = keys[-n:]
    leg_gross = min(gross * 0.5, max_abs * n)
    each = leg_gross / n
    out = {k: each for k in long_keys}
    out.update({k: -each for k in short_keys})
    return out


def _zscore_scale(values: Mapping[str, float], gross: float, max_abs: float) -> dict[str, float]:
    if len(values) < 2:
        return {}
    keys = list(values)
    arr = np.array([values[k] for k in keys], dtype=float)
    std = float(arr.std(ddof=1))
    if not np.isfinite(std) or std <= 0.0:
        return {}
    arr = (arr - float(arr.mean())) / std
    arr = arr - float(arr.mean())
    return _scale_signed(dict(zip(keys, arr, strict=True)), gross, max_abs)


def _returns(hist) -> np.ndarray:
    closes = np.array([entry.bar.close for entry in hist], dtype=float)
    if closes.size < 2 or not bool(np.all(np.isfinite(closes))):
        return np.empty(0, dtype=float)
    return closes[1:] / closes[:-1] - 1.0


class SignalSleeve:
    history_window = 180
    warmup_bars = 180

    def __init__(self, kind: str, interval_days: int) -> None:
        self.kind = kind
        self.interval_ns = interval_days * DAY_NS
        self.required_streams = frozenset({"funding"}) if kind == "funding" else frozenset()
        self._weights: dict[str, float] = {}

    def on_bar(self, ts_event, bars, aux) -> None:
        return None

    def _alpha(self, sym: str, hist) -> float:
        if self.kind == "funding":
            if len(hist) < 42:
                return float("nan")
            vals = np.array(
                [entry.aux.get("funding", float("nan")) for entry in hist[-42:]], dtype=float
            )
            if not bool(np.all(np.isfinite(vals))):
                return float("nan")
            return -float(vals.mean())

        closes = np.array([entry.bar.close for entry in hist], dtype=float)
        if closes.size < 97 or not bool(np.all(np.isfinite(closes))):
            return float("nan")
        rets = closes[1:] / closes[:-1] - 1.0
        if self.kind in ("momentum", "ts_momentum"):
            momentum = closes[-1] / closes[-97] - 1.0
            vol = float(rets[-24:].std(ddof=1))
            if not np.isfinite(vol) or vol <= 1e-5:
                return float("nan")
            out = momentum / vol
            return float(np.clip(out, -2.0, 2.0)) if self.kind == "ts_momentum" else float(out)
        if self.kind == "low_vol":
            if rets.size < 96:
                return float("nan")
            vol = float(rets[-96:].std(ddof=1))
            return -vol if np.isfinite(vol) else float("nan")
        raise ValueError(self.kind)

    def target_weights(self, ctx: PortfolioContext) -> Mapping[str, float]:
        anchor_ns = MONDAY_EPOCH_NS if self.interval_ns == 7 * DAY_NS else 0
        if (ctx.ts_event - anchor_ns) % self.interval_ns != 0:
            return dict(self._weights)
        raw = {}
        for sym in ctx.symbols:
            hist = ctx.bar_history.get(sym, ())
            value = self._alpha(sym, hist)
            if np.isfinite(value) and ctx.active_mask.get(sym, False):
                raw[sym] = value
        raw = _winsorize(raw)
        if self.kind == "funding":
            weights = _top_bottom(raw, n=3, gross=1.0, max_abs=0.10)
        elif self.kind in ("momentum", "low_vol"):
            weights = _zscore_scale(raw, gross=1.0, max_abs=0.10)
        else:
            weights = _scale_signed(raw, gross=1.0, max_abs=0.10)
        self._weights = dict(weights)
        return dict(self._weights)

    def save_state(self) -> dict[str, Any]:
        return {"weights": dict(self._weights)}

    def load_state(self, state: Mapping[str, Any]) -> None:
        raw = state.get("weights", {})
        self._weights = {str(k): float(v) for k, v in raw.items()} if isinstance(raw, Mapping) else {}

    def reset(self) -> None:
        self._weights.clear()


@nt.strategy
def composite_multi_sleeve(
    funding_weight: Annotated[float, nt.Choice(0.55)] = 0.55,
    momentum_weight: Annotated[float, nt.Choice(0.15)] = 0.15,
    low_vol_weight: Annotated[float, nt.Choice(0.20)] = 0.20,
    ts_momentum_weight: Annotated[float, nt.Choice(0.10)] = 0.10,
    use_allocator: Annotated[bool, nt.Choice(False, True)] = False,
) -> nt.Strategy:
    allocator = (
        nt.EwmaVolTargetAllocator(target_vol=0.12, min_days=20, max_scale=1.5)
        if use_allocator
        else None
    )
    model = nt.CompositePortfolioModel(
        [
            nt.SleeveSpec("funding", SignalSleeve("funding", 4), weight_scale=funding_weight),
            nt.SleeveSpec("momentum", SignalSleeve("momentum", 2), weight_scale=momentum_weight),
            nt.SleeveSpec("low_vol", SignalSleeve("low_vol", 7), weight_scale=low_vol_weight),
            nt.SleeveSpec(
                "ts_momentum", SignalSleeve("ts_momentum", 4), weight_scale=ts_momentum_weight
            ),
        ],
        base_timeframe="4h",
        max_gross_leverage=1.0,
        allocator=allocator,
    )
    liquidity = nt.stream("quote_vol").sma(24) >= 1_000_000.0
    return (
        nt.Strategy("composite_multi_sleeve")
        .use(adapter())
        .universe(where=liquidity, min_age="30d", max_stale="1d")
        .weights(model=model, every="4h", drift=0.05)
    )


strategy = composite_multi_sleeve()
