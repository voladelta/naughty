"""Pluggable live/paper venue protocol and generic NautilusTrader venue adapter.

Allows ``nt.paper()`` and ``nt.live()`` to execute on ANY venue supported by
NautilusTrader (Hyperliquid, Binance, OKX, Bybit, Kraken, dYdX, Deribit,
Coinbase, Lighter, Polymarket, Kalshi, Interactive Brokers, or custom
user-supplied factories/configs) without hardcoding a single exchange.
"""

import importlib
import inspect
import pkgutil
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Protocol, TypeIs, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

lazy import nautilus_trader.adapters as _nt_adapters_pkg
lazy from nautilus_trader.adapters.sandbox import SandboxExecutionClientConfig
lazy from nautilus_trader.execution import FeeModel, MakerTakerFeeModel
lazy from nautilus_trader.model import (
    AccountType,
    InstrumentId,
    Money,
    OmsType,
    Venue,
)

from naughty.adapters.base import AdapterError, BaseAdapter
from naughty.runner.venues import Fees
from naughty.streams import AdapterCapabilities
lazy from naughty.adapters.binance import Binance
lazy from naughty.adapters.hyperliquid import Hyperliquid

_EXCHANGE_MODULE_ALIASES: dict[str, str] = {
    "ax": "architect_ax",
    "architect": "architect_ax",
    "architect_ax": "architect_ax",
    "betfair": "betfair",
    "binance": "binance",
    "bybit": "bybit",
    "coinbase": "coinbase",
    "deribit": "deribit",
    "derive": "derive",
    "dydx": "dydx",
    "hl": "hyperliquid",
    "hyperliquid": "hyperliquid",
    "ib": "interactive_brokers",
    "ibkr": "interactive_brokers",
    "interactive_brokers": "interactive_brokers",
    "kalshi": "kalshi",
    "kraken": "kraken",
    "lighter": "lighter",
    "okx": "okx",
    "polymarket": "polymarket",
}

_DEFAULT_QUOTE_CURRENCY_BY_VENUE: dict[str, str] = {
    "HYPERLIQUID": "USDC",
    "BINANCE": "USDT",
    "OKX": "USDT",
    "BYBIT": "USDT",
    "DERIBIT": "USDC",
    "DYDX": "USDC",
    "KRAKEN": "USD",
    "COINBASE": "USD",
    "LIGHTER": "USDC",
    "POLYMARKET": "USDC",
    "KALSHI": "USD",
}

_STANDARD_LIVE_STREAMS: frozenset[str] = frozenset(
    {
        "mark_px",
        "index_px",
        "funding",
        "spread",
        "bid_sz",
        "ask_sz",
        "l1_depth_usd",
        "buy_vol",
        "sell_vol",
    }
)
_SPOT_LIVE_STREAMS: frozenset[str] = frozenset(
    {
        "spread",
        "bid_sz",
        "ask_sz",
        "l1_depth_usd",
        "buy_vol",
        "sell_vol",
    }
)
_SPOT_ONLY_EXCHANGES: frozenset[str] = frozenset(
    {
        "betfair",
        "coinbase",
        "interactive_brokers",
        "kalshi",
        "polymarket",
    }
)


@runtime_checkable
class LiveVenueAdapter(Protocol):
    """Protocol satisfied by any venue adapter usable in ``nt.paper()`` and ``nt.live()``."""

    @property
    def venue_name(self) -> str:
        """Nautilus venue/client identifier (e.g. ``'HYPERLIQUID'``, ``'BINANCE'``, ``'OKX'``)."""
        ...

    @property
    def environment_label(self) -> str:
        """Human-readable environment label (e.g. ``'mainnet'``, ``'testnet'``, ``'demo'``)."""
        ...

    @property
    def quote_currency(self) -> str:
        """Settlement/quote currency code for this venue (e.g. ``'USDC'``, ``'USDT'``)."""
        ...

    def capabilities(self) -> AdapterCapabilities: ...

    def resolve_instrument_id(self, symbol: str) -> str:
        """Normalize a strategy symbol into a Nautilus ``InstrumentId`` string for this venue."""
        ...

    def canonical_symbol(self, symbol: str) -> str:
        """Normalize a symbol or instrument ID string to its canonical venue symbol."""
        ...

    def build_data_client_factory(self) -> Any:
        """Return the Nautilus live data client factory instance for this venue."""
        ...

    def build_exec_client_factory(self) -> Any:
        """Return the Nautilus live execution client factory instance for this venue."""
        ...

    def build_data_client_config(self, **kwargs: Any) -> Any:
        """Return the Nautilus live data client config for this venue."""
        ...

    def build_sandbox_exec_config(
        self,
        *,
        capital: float = 100_000.0,
        fees: Fees | None = None,
        fee_model: FeeModel | None = None,
    ) -> SandboxExecutionClientConfig:
        """Return a Nautilus ``SandboxExecutionClientConfig`` for paper trading on this venue."""
        ...

    def build_live_exec_config(self, **kwargs: Any) -> Any:
        """Return the Nautilus live execution client config for this venue."""
        ...


def is_live_venue_adapter(obj: object) -> TypeIs[LiveVenueAdapter]:
    """Return ``True`` when ``obj`` implements ``LiveVenueAdapter`` with live/exec support."""
    if not isinstance(obj, LiveVenueAdapter):
        return False
    caps = obj.capabilities()
    return bool(caps.supports_live and caps.supports_execution)


def build_sandbox_exec_config(
    *,
    venue: Venue | str,
    quote_currency: str,
    default_fees: Fees,
    capital: float = 100_000.0,
    fees: Fees | None = None,
    fee_model: FeeModel | None = None,
    account_type: AccountType | str = "MARGIN",
    oms_type: OmsType | str = "NETTING",
) -> SandboxExecutionClientConfig:
    """Build a Nautilus ``SandboxExecutionClientConfig`` for paper trading on any venue."""
    if fee_model is not None:
        if not isinstance(fee_model, FeeModel):
            raise TypeError(f"fee_model must be a Nautilus FeeModel, got {type(fee_model)!r}")
        resolved_fee_model: FeeModel = fee_model
    else:
        active_fees = fees if fees is not None else default_fees
        resolved_fee_model = MakerTakerFeeModel(
            Decimal(f"{active_fees.maker:.8f}"),
            Decimal(f"{active_fees.taker:.8f}"),
        )
    resolved_venue = venue if isinstance(venue, Venue) else Venue(str(venue))
    resolved_acct = (
        getattr(AccountType, account_type, AccountType.MARGIN)
        if isinstance(account_type, str)
        else account_type
    )
    resolved_oms = (
        getattr(OmsType, oms_type, OmsType.NETTING) if isinstance(oms_type, str) else oms_type
    )
    return SandboxExecutionClientConfig(
        venue=resolved_venue,
        starting_balances=[Money.from_str(f"{float(capital):.2f} {quote_currency}")],
        oms_type=resolved_oms,
        account_type=resolved_acct,
        fee_model=resolved_fee_model,
    )


@dataclass(frozen=True, slots=True)
class _DiscoveredAdapter:
    venue_name: str
    data_factory_cls: Any
    exec_factory_cls: Any
    data_config_cls: Any
    exec_config_cls: Any


def _discover_nautilus_adapter_exports(exchange: str) -> _DiscoveredAdapter:
    """Introspect ``nautilus_trader.adapters.<exchange>`` for factories, configs, and venue name."""
    key = exchange.strip().lower().replace("-", "_")
    mod_name = _EXCHANGE_MODULE_ALIASES.get(key, key)
    full_mod = f"nautilus_trader.adapters.{mod_name}"
    try:
        mod = importlib.import_module(full_mod)
    except Exception as exc:
        available = ", ".join(list_supported_nautilus_venues())
        raise AdapterError(
            f"Unknown or unavailable NautilusTrader adapter {exchange!r} "
            f"(tried {full_mod!r}). Available live adapters: {available}"
        ) from exc

    data_factory_cls = None
    exec_factory_cls = None
    data_config_cls = None
    exec_config_cls = None
    venue_str: str | None = None

    for attr_name in dir(mod):
        if attr_name.startswith("_"):
            continue
        val = getattr(mod, attr_name)
        if attr_name.endswith("DataClientFactory") and data_factory_cls is None:
            data_factory_cls = val
        elif (
            attr_name.endswith(("ExecutionClientFactory", "ExecClientFactory"))
        ) and exec_factory_cls is None:
            exec_factory_cls = val
        elif attr_name.endswith("DataClientConfig") and data_config_cls is None:
            data_config_cls = val
        elif (
            attr_name.endswith(("ExecutionClientConfig", "ExecClientConfig"))
        ) and exec_config_cls is None:
            exec_config_cls = val

    # Resolve canonical venue string constant (e.g. OKX = "OKX", BYBIT = "BYBIT", AX = "AX")
    for attr_name in dir(mod):
        if attr_name.endswith("_VENUE") and attr_name.isupper():
            base = attr_name[: -len("_VENUE")]
            candidate = getattr(mod, base, None)
            if isinstance(candidate, str) and candidate:
                venue_str = candidate
                break
            v_obj = getattr(mod, attr_name, None)
            if v_obj is not None:
                venue_str = str(v_obj)
                break

    if venue_str is None:
        venue_str = mod_name.upper()

    if data_factory_cls is None or exec_factory_cls is None:
        raise AdapterError(
            f"Nautilus adapter {full_mod!r} does not export both a DataClientFactory and "
            f"ExecutionClientFactory (data={data_factory_cls}, exec={exec_factory_cls})."
        )

    return _DiscoveredAdapter(
        venue_name=venue_str,
        data_factory_cls=data_factory_cls,
        exec_factory_cls=exec_factory_cls,
        data_config_cls=data_config_cls,
        exec_config_cls=exec_config_cls,
    )


def list_supported_nautilus_venues() -> tuple[str, ...]:
    """Return sorted names of installed NautilusTrader adapters that support live execution."""
    venues: list[str] = []
    for mod_info in pkgutil.iter_modules(_nt_adapters_pkg.__path__):
        name = mod_info.name
        if name in {"sandbox", "tardis", "databento", "coinapi", "finfeed", "blockchain"}:
            continue
        try:
            mod = importlib.import_module(f"nautilus_trader.adapters.{name}")
        except Exception:
            continue
        names = dir(mod)
        has_data = any(n.endswith("DataClientFactory") for n in names)
        has_exec = any(n.endswith(("ExecutionClientFactory", "ExecClientFactory")) for n in names)
        if has_data and has_exec:
            venues.append(name)
    return tuple(sorted(venues))


def _filter_supported_kwargs(
    callable_obj: Any,
    kwargs: Mapping[str, Any],
    *,
    fallback_all: bool = True,
) -> dict[str, Any]:
    """Filter non-``None`` entries of ``kwargs`` to keyword params accepted by ``callable_obj``."""
    non_null = {k: v for k, v in kwargs.items() if v is not None}
    if not non_null:
        return {}
    try:
        sig = inspect.signature(callable_obj)
    except TypeError, ValueError:
        return non_null if fallback_all else {}
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return non_null
    return {
        k: v
        for k, v in non_null.items()
        if (param := params.get(k)) is not None
        and param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }


def discover_venue_live_universe(
    live_venue: Any,
    *,
    exclude: set[str] | frozenset[str] = frozenset(),
    account_address: str | None = None,
    vault_address: str | None = None,
) -> list[str] | None:
    """Invoke ``live_venue.discover_live_universe``.

    Forwards non-empty ``account_address`` / ``vault_address`` only when accepted by the
    venue callable's signature (explicit keyword parameters or ``**kwargs``), preserving
    compatibility with adapters whose ``discover_live_universe`` only accepts ``exclude=``.

    Returns ``None`` when ``live_venue`` does not implement ``discover_live_universe``.
    """
    fn = getattr(live_venue, "discover_live_universe", None)
    if not callable(fn):
        return None
    extra = _filter_supported_kwargs(
        fn,
        {
            "account_address": account_address.strip() or None if account_address else None,
            "vault_address": vault_address.strip() or None if vault_address else None,
        },
        fallback_all=False,
    )
    return list(fn(exclude=set(exclude), **extra))


class NautilusVenue(BaseAdapter):
    """Generic pluggable live/paper venue adapter for ANY NautilusTrader exchange.

    Works out of the box with OKX, Bybit, Kraken, dYdX, Deribit, Coinbase,
    Lighter, Polymarket, Kalshi, Betfair, Derive, Architect AX, Interactive
    Brokers, or any custom NautilusTrader adapter via explicit factories/configs.

    Examples::

        # Auto-discovered from nautilus_trader.adapters.okx:
        okx = nt.NautilusVenue("okx", data_kwargs={"instrument_types": ...})
        nt.paper(strat, timeframe="1h", symbols=["BTC-USDT-SWAP"], venue=okx)

        # Explicit Nautilus configs:
        okx = nt.NautilusVenue(
            "okx",
            data_config=OKXDataClientConfig(...),
            exec_config=OKXExecutionClientConfig(...),
        )

        # Custom / third-party Nautilus adapter:
        custom = nt.NautilusVenue(
            "MY_EXCHANGE",
            data_factory=MyDataFactory(),
            exec_factory=MyExecFactory(),
            data_config=MyDataConfig(...),
            exec_config=MyExecConfig(...),
        )
    """

    def __init__(
        self,
        exchange: str,
        *,
        venue_name: str | None = None,
        environment: str = "live",
        quote_currency: str | None = None,
        account_type: str = "MARGIN",
        oms_type: str = "NETTING",
        fees: Fees | None = None,
        data_factory: Any = None,
        exec_factory: Any = None,
        data_config: Any = None,
        exec_config: Any = None,
        data_kwargs: Mapping[str, Any] | None = None,
        exec_kwargs: Mapping[str, Any] | None = None,
        symbol_normalizer: Callable[[str], str] | None = None,
        universe_fetcher: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        if not isinstance(exchange, str) or not exchange.strip():
            raise ValueError("exchange must be a non-empty string")
        self._exchange = exchange.strip()
        self._name = f"nautilus_{self._exchange.lower().replace('-', '_')}"
        self._environment = str(environment).strip().lower() or "live"
        self._account_type_name = str(account_type).strip().upper()
        self._oms_type_name = str(oms_type).strip().upper()
        self._fees = fees if fees is not None else Fees(maker=0.0002, taker=0.0005)
        self._data_config = data_config
        self._exec_config = exec_config
        self._data_kwargs = dict(data_kwargs) if data_kwargs is not None else {}
        self._exec_kwargs = dict(exec_kwargs) if exec_kwargs is not None else {}
        self._symbol_normalizer = symbol_normalizer
        self._universe_fetcher = universe_fetcher

        if data_factory is not None and exec_factory is not None:
            self._data_factory_obj = data_factory
            self._exec_factory_obj = exec_factory
            self._data_factory_cls = None
            self._exec_factory_cls = None
            self._data_config_cls = None
            self._exec_config_cls = None
            self._venue_name = (venue_name or self._exchange).strip().upper()
        else:
            discovered = _discover_nautilus_adapter_exports(self._exchange)
            self._data_factory_obj = data_factory
            self._exec_factory_obj = exec_factory
            self._data_factory_cls = discovered.data_factory_cls
            self._exec_factory_cls = discovered.exec_factory_cls
            self._data_config_cls = discovered.data_config_cls
            self._exec_config_cls = discovered.exec_config_cls
            self._venue_name = (venue_name or discovered.venue_name).strip().upper()

        self._quote_currency = (
            quote_currency.strip().upper()
            if quote_currency is not None
            else _DEFAULT_QUOTE_CURRENCY_BY_VENUE.get(self._venue_name, "USDT")
        )

    @property
    def exchange(self) -> str:
        return self._exchange

    @property
    def venue_name(self) -> str:
        return self._venue_name

    @property
    def environment_label(self) -> str:
        return self._environment

    @property
    def fees(self) -> Fees:
        return self._fees

    @property
    def quote_currency(self) -> str:
        return self._quote_currency

    @property
    def bars_timestamp_on_close(self) -> bool | None:
        """Return ``bars_timestamp_on_close`` from the Nautilus data config when exposed."""
        if self._data_config is not None:
            raw = getattr(self._data_config, "bars_timestamp_on_close", None)
            return raw if isinstance(raw, bool) else None
        if "bars_timestamp_on_close" in self._data_kwargs:
            raw = self._data_kwargs["bars_timestamp_on_close"]
            return raw if isinstance(raw, bool) else None
        if self._data_config_cls is not None:
            try:
                raw = getattr(self._data_config_cls(), "bars_timestamp_on_close", None)
            except Exception:
                return None
            return raw if isinstance(raw, bool) else None
        return None

    def capabilities(self) -> AdapterCapabilities:
        norm_exchange = self._exchange.lower().replace("-", "_")
        streams = (
            _SPOT_LIVE_STREAMS if norm_exchange in _SPOT_ONLY_EXCHANGES else _STANDARD_LIVE_STREAMS
        )
        return AdapterCapabilities(
            name=self._name,
            provides_ohlcv=False,
            provides_streams=streams,
            resolutions=frozenset({"bar", "tick"}),
            supports_execution=True,
            supports_live=True,
            tradeable=True,
            symbols=None,
            default_fees=self._fees,
        )

    def canonical_symbol(self, symbol: str) -> str:
        cleaned = symbol.strip()
        if not cleaned:
            raise ValueError("symbol must be non-empty")
        suffix = f".{self._venue_name}"
        if cleaned.upper().endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
        if self._symbol_normalizer is not None:
            return self._symbol_normalizer(cleaned)
        return cleaned

    def resolve_instrument_id(self, symbol: str) -> str:
        cleaned = symbol.strip()
        if not cleaned:
            raise ValueError("symbol must be non-empty")
        if "." in cleaned:
            return str(InstrumentId.from_str(cleaned))
        canon = self.canonical_symbol(cleaned)
        return str(InstrumentId.from_str(f"{canon}.{self._venue_name}"))

    def build_data_client_factory(self) -> Any:
        if self._data_factory_obj is not None:
            return self._data_factory_obj
        if self._data_factory_cls is None:
            raise AdapterError(f"No data client factory configured for venue {self._venue_name!r}")
        return self._data_factory_cls()

    def build_exec_client_factory(self) -> Any:
        if self._exec_factory_obj is not None:
            return self._exec_factory_obj
        if self._exec_factory_cls is None:
            raise AdapterError(
                f"No execution client factory configured for venue {self._venue_name!r}"
            )
        return self._exec_factory_cls()

    def _build_client_config(
        self,
        *,
        explicit_cfg: Any,
        cfg_cls: Any,
        base_kwargs: Mapping[str, Any],
        extra_kwargs: Mapping[str, Any],
        label: str,
    ) -> Any:
        if explicit_cfg is not None:
            return explicit_cfg
        if cfg_cls is None:
            raise AdapterError(f"No {label} config class available for {self._venue_name!r}")
        return cfg_cls(**_filter_supported_kwargs(cfg_cls, {**base_kwargs, **extra_kwargs}))

    def build_data_client_config(self, **kwargs: Any) -> Any:
        return self._build_client_config(
            explicit_cfg=self._data_config,
            cfg_cls=self._data_config_cls,
            base_kwargs=self._data_kwargs,
            extra_kwargs=kwargs,
            label="data client",
        )

    def build_sandbox_exec_config(
        self,
        *,
        capital: float = 100_000.0,
        fees: Fees | None = None,
        fee_model: FeeModel | None = None,
    ) -> SandboxExecutionClientConfig:
        return build_sandbox_exec_config(
            venue=self._venue_name,
            quote_currency=self._quote_currency,
            default_fees=self._fees,
            capital=capital,
            fees=fees,
            fee_model=fee_model,
            account_type=self._account_type_name,
            oms_type=self._oms_type_name,
        )

    def build_live_exec_config(self, **kwargs: Any) -> Any:
        return self._build_client_config(
            explicit_cfg=self._exec_config,
            cfg_cls=self._exec_config_cls,
            base_kwargs=self._exec_kwargs,
            extra_kwargs=kwargs,
            label="execution client",
        )

    def discover_live_universe(self, *, exclude: set[str] | None = None) -> tuple[str, ...]:
        """Discover tradeable symbols on this venue if a ``universe_fetcher`` was provided."""
        if self._universe_fetcher is None:
            raise AdapterError(
                f"Dynamic universe discovery for NautilusVenue({self._exchange!r}) requires "
                "passing a universe_fetcher callable or explicit symbols=[...]."
            )
        excl = {s.upper() for s in (exclude or set())}
        syms = [self.canonical_symbol(s) for s in self._universe_fetcher()]
        return tuple(sorted({s for s in syms if s.upper() not in excl}))

    def __repr__(self) -> str:
        return (
            f"NautilusVenue(exchange={self._exchange!r}, venue={self._venue_name!r}, "
            f"environment={self._environment!r})"
        )


def resolve_live_venue(
    venue: str | LiveVenueAdapter | None,
    *,
    default_hip3: bool = False,
    data_kwargs: Mapping[str, Any] | None = None,
    exec_kwargs: Mapping[str, Any] | None = None,
) -> LiveVenueAdapter:
    """Resolve a venue name or adapter instance to a ``LiveVenueAdapter``.

    Accepts:
    - ``None`` -> ``Hyperliquid(hip3=default_hip3)`` (backward-compatible default)
    - Any ``LiveVenueAdapter`` instance (``Hyperliquid``, ``Binance``, ``NautilusVenue``, ...)
    - Venue name string:
      - ``"hyperliquid"`` / ``"hl"`` -> ``Hyperliquid(hip3=default_hip3)``
      - ``"binance"`` / ``"binance_usdm"`` / ``"binance_perp"`` -> ``Binance(market="usdm")``
      - ``"binance_spot"`` -> ``Binance(market="spot")``
      - ``"binance_coinm"`` -> ``Binance(market="coinm")``
      - Any NautilusTrader adapter name (e.g. ``"okx"``, ``"bybit"``, ``"kraken"``,
        ``"dydx"``, ``"deribit"``, ``"coinbase"``, ``"lighter"``, ...) -> ``NautilusVenue(name)``
    """
    if venue is None:
        return Hyperliquid(hip3=default_hip3)
    if isinstance(venue, LiveVenueAdapter):
        caps = venue.capabilities()
        if not (caps.supports_live and caps.supports_execution):
            raise AdapterError(
                f"Adapter {venue!r} does not support live execution "
                f"(supports_live={caps.supports_live}, "
                f"supports_execution={caps.supports_execution})."
            )
        return venue
    if not isinstance(venue, str) or not venue.strip():
        raise TypeError(
            f"venue must be a venue name string, LiveVenueAdapter, or None; got {type(venue)!r}"
        )

    key = venue.strip().lower().replace("-", "_")
    if key in {"hyperliquid", "hl"}:
        return Hyperliquid(hip3=default_hip3)
    binance_market = _BINANCE_MARKET_ALIASES.get(key)
    if binance_market is not None:
        return Binance(market=binance_market)

    return NautilusVenue(
        key,
        data_kwargs=data_kwargs,
        exec_kwargs=exec_kwargs,
    )


_BINANCE_MARKET_ALIASES: dict[str, Any] = {
    "binance": "usdm",
    "binance_usdm": "usdm",
    "binance_perp": "usdm",
    "binance_futures": "usdm",
    "binance_spot": "spot",
    "binance_coinm": "coinm",
    "binance_cm": "coinm",
}


__all__ = [
    "LiveVenueAdapter",
    "NautilusVenue",
    "discover_venue_live_universe",
    "is_live_venue_adapter",
    "list_supported_nautilus_venues",
    "resolve_live_venue",
]
