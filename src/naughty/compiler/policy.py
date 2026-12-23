"""Declarative position-policy runtime (Mode C) for fill-aware strategies.

The policy itself is an immutable ``OrderPlan``. This runtime owns only explicit,
checkpointed execution state and translates evaluated intents into Nautilus orders
through a small non-reentrant slot reconciler.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from nautilus_trader.model import ClientOrderId, OrderSide, TimeInForce

from naughty.compiler.strategy import NaughtyStrategy, NaughtyStrategyConfig
from naughty.expr import CompilationError, ExprDType
from naughty.policy.expr import PolicyEvalContext, evaluate
from naughty.policy.specs import (
    ActionSpec,
    OrderPlan,
    SlotSpec,
    StateVar,
    iter_market_exprs,
)

if TYPE_CHECKING:
    from naughty.strategy.builder import Strategy
    from naughty.strategy.plan import StrategyPlan

logger = logging.getLogger(__name__)
_QTY_EPS: Final[float] = 1e-12
_FLOAT_DT: Final = ExprDType.FLOAT
_BOOL_DT: Final = ExprDType.BOOL


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if hasattr(value, "as_double"):
            return float(value.as_double())
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass(slots=True)
class _PolicyOrder:
    cid: Any
    slot: str
    kind: str  # "limit" | "action"
    side: str
    price: float
    qty: float
    reduce_only: bool
    filled: float = 0.0
    pending_cancel: bool = False

    @property
    def remaining(self) -> float:
        return max(0.0, self.qty - self.filled)


@dataclass(frozen=True, slots=True)
class _RestingIntent:
    slot: str
    side: str
    price: float
    qty: float
    reduce_only: bool


@dataclass(frozen=True, slots=True)
class _ActionIntent:
    slot: str
    side: str
    qty: float
    reduce_only: bool
    ref_price: float = 0.0


class PolicyStrategy(NaughtyStrategy):
    """Executes an immutable ``OrderPlan`` with explicit state and slot reconciliation."""

    def __init__(
        self,
        config: NaughtyStrategyConfig,
        *,
        strategy_spec: Strategy,
        plan: StrategyPlan,
    ) -> None:
        super().__init__(config=config, strategy_spec=strategy_spec, plan=plan)
        if plan.mode.value != "policy" or plan.policy_spec is None:
            raise CompilationError("PolicyStrategy requires a policy-mode StrategyPlan.")
        spec = plan.policy_spec
        if not isinstance(spec, OrderPlan):
            raise CompilationError("StrategyPlan.policy_spec must be an OrderPlan.")
        self._policy_plan: OrderPlan = spec
        self._policy_state_vars: tuple[StateVar, ...] = tuple(spec.state)
        self._policy_state_names: tuple[str, ...] = tuple(v.name for v in self._policy_state_vars)
        self._policy_values: dict[str, float | bool] = {
            v.name: v.init for v in self._policy_state_vars
        }
        self._policy_market_exprs = iter_market_exprs(spec)
        self._policy_market_keys = tuple(e.cse_key() for e in self._policy_market_exprs)
        if len(self._policy_market_keys) != len(plan.policy_market_slots):
            raise CompilationError(
                "Policy market-slot compilation mismatch between policy spec and StrategyPlan."
            )
        self._policy_iid = self._tradable_inst_ids[0]
        self._policy_symbol = self._tradable_symbols[0]
        sym_idx = self._tape.sym_to_idx.get(self._policy_symbol)
        if sym_idx is None:
            raise CompilationError("Policy strategy symbol is not present in the compiled tape.")
        self._policy_sym_idx: int = sym_idx
        self._policy_inst: Any = None
        self._policy_tick = 0.0
        self._policy_min_notional = 0.0
        self._policy_initialized = False
        self._policy_initial_balance = 0.0
        self._policy_realized = 0.0
        self._policy_fees = 0.0
        self._policy_qty = 0.0
        self._policy_avg_px = 0.0
        self._policy_last_fill_ts = 0
        self._policy_last_flatten_ts = 0
        self._policy_active: dict[Any, _PolicyOrder] = {}
        self._policy_last_action_bar: dict[str, int] = {}
        self._policy_env = PolicyEvalContext()
        self._policy_last_bar: tuple[float, float, float, float, int] | None = None
        self._policy_reconciling = False
        self._policy_in_bar_step = False
        self._policy_fill_during_reconcile = False
        self._policy_pending_reconcile = False
        self._policy_loaded_from_checkpoint = False
        self._policy_ledger_error: str | None = None
        self._policy_last_blocked: set[str] = set()
        self._policy_bar_ts_ns = int(self._tape.sub_tapes[self._tape.base_tf_idx].tf_ns)

    # ------------------------------------------------------------ lifecycle
    def on_start(self) -> None:
        super().on_start()
        self._policy_ensure_initialized()

    def on_reset(self) -> None:
        super().on_reset()
        self.naughty_policy_reset()

    def naughty_policy_reset(self) -> None:
        self._policy_values = {v.name: v.init for v in self._policy_state_vars}
        self._policy_initialized = False
        self._policy_initial_balance = 0.0
        self._policy_realized = 0.0
        self._policy_fees = 0.0
        self._policy_qty = 0.0
        self._policy_avg_px = 0.0
        self._policy_last_fill_ts = 0
        self._policy_last_flatten_ts = 0
        self._policy_active.clear()
        self._policy_last_action_bar.clear()
        self._policy_last_bar = None
        self._policy_reconciling = False
        self._policy_in_bar_step = False
        self._policy_fill_during_reconcile = False
        self._policy_pending_reconcile = False
        self._policy_loaded_from_checkpoint = False
        self._policy_ledger_error = None
        self._policy_last_blocked.clear()

    def _bind_policy_instrument(self) -> bool:
        if self._policy_inst is not None:
            return True
        try:
            inst = self.cache.instrument(self._policy_iid)
        except RuntimeError:
            return False
        if inst is None:
            return False
        self._policy_inst = inst
        price_inc = getattr(inst, "price_increment", None)
        tick = _as_float(price_inc, 0.0)
        if tick <= 0.0:
            tick = _as_float(getattr(inst, "tick_size", None), 0.0)
        self._policy_tick = tick
        self._policy_min_notional = _as_float(getattr(inst, "min_notional", None), 0.0)
        return True

    def _policy_reconcile_loaded_state(self) -> None:
        try:
            open_orders = self.cache.orders_open(instrument_id=self._policy_iid)
        except Exception:
            open_orders = None
        if open_orders is not None:
            open_map = {str(o.client_order_id): o for o in open_orders}
            for cid in list(self._policy_active):
                if str(cid) not in open_map:
                    self._policy_active.pop(cid, None)
            known = {str(cid) for cid in self._policy_active}
            strategy_id = str(self.strategy_id)
            for cid_str, order in open_map.items():
                if cid_str in known or str(getattr(order, "strategy_id", "")) != strategy_id:
                    continue
                with contextlib.suppress(Exception):
                    self.cancel_order(order.client_order_id)
        # Fail closed on authoritative live/paper position mismatch.
        is_live = bool(getattr(self._barrier, "is_live", False))
        if not is_live:
            return
        try:
            net = float(self.portfolio.net_position(self._policy_iid))
        except RuntimeError:
            return
        if net < -_QTY_EPS:
            self._policy_ledger_error = (
                f"policy v1 is long-only but broker position is short ({net:.8f})"
            )
            logger.error(self._policy_ledger_error)
            return
        if abs(abs(net) - self._policy_qty) > 1e-8:
            self._policy_ledger_error = (
                "policy checkpoint position does not reconcile to broker position: "
                f"ledger={self._policy_qty:.8f}, broker={net:.8f}"
            )
            logger.error(self._policy_ledger_error)

    def _policy_ensure_initialized(self) -> bool:
        if not self._bind_policy_instrument():
            return False
        if self._policy_initialized:
            if self._policy_loaded_from_checkpoint:
                self._policy_loaded_from_checkpoint = False
                self._policy_reconcile_loaded_state()
            return self._policy_ledger_error is None
        eq = float(self.naughty_current_equity())
        if not math.isfinite(eq) or eq <= 0.0:
            return False
        try:
            net = float(self.portfolio.net_position(self._policy_iid))
        except RuntimeError:
            net = 0.0
        if net < -_QTY_EPS:
            self._policy_ledger_error = (
                f"policy v1 is long-only but pre-existing position is short ({net:.8f})"
            )
            logger.error(self._policy_ledger_error)
            return False
        avg = 0.0
        if abs(net) > _QTY_EPS:
            try:
                open_pos = self.cache.positions_open(
                    instrument_id=self._policy_iid, strategy_id=self.strategy_id
                )
                if not open_pos:
                    open_pos = self.cache.positions_open(instrument_id=self._policy_iid)
                if open_pos:
                    avg = float(open_pos[0].avg_px_open)
            except RuntimeError:
                pass
        unreal = 0.0
        if abs(net) > _QTY_EPS:
            try:
                unreal = sum(_as_float(m) for m in self.portfolio.unrealized_pnls())
            except Exception:
                unreal = 0.0
        self._policy_initial_balance = eq - unreal
        self._policy_qty = abs(net)
        self._policy_avg_px = avg if abs(net) > _QTY_EPS else 0.0
        self._policy_initialized = True
        return True

    def _policy_save_state(self) -> bytes:
        payload = {
            "initialized": self._policy_initialized,
            "initial_balance": self._policy_initial_balance,
            "realized": self._policy_realized,
            "fees": self._policy_fees,
            "qty": self._policy_qty,
            "avg_px": self._policy_avg_px,
            "last_fill_ts": self._policy_last_fill_ts,
            "last_flatten_ts": self._policy_last_flatten_ts,
            "last_action_bar": dict(self._policy_last_action_bar),
            "last_bar": list(self._policy_last_bar) if self._policy_last_bar is not None else None,
            "state": self._policy_values,
            "orders": [
                {
                    "cid": str(o.cid),
                    "slot": o.slot,
                    "kind": o.kind,
                    "side": o.side,
                    "price": o.price,
                    "qty": o.qty,
                    "reduce_only": o.reduce_only,
                    "filled": o.filled,
                    "pending_cancel": o.pending_cancel,
                }
                for o in self._policy_active.values()
            ],
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    def naughty_policy_values(self) -> dict[str, float | bool]:
        return dict(self._policy_values)

    def naughty_policy_save_state(self) -> bytes:
        return self._policy_save_state()

    def naughty_policy_load_state(self, payload: bytes) -> None:
        if not payload:
            return
        data = json.loads(payload.decode())
        self._policy_initialized = bool(data.get("initialized", False))
        self._policy_loaded_from_checkpoint = bool(self._policy_initialized)
        self._policy_initial_balance = float(data.get("initial_balance", 0.0))
        self._policy_realized = float(data.get("realized", 0.0))
        self._policy_fees = float(data.get("fees", 0.0))
        self._policy_qty = float(data.get("qty", 0.0))
        self._policy_avg_px = float(data.get("avg_px", 0.0))
        self._policy_last_fill_ts = int(data.get("last_fill_ts", 0))
        self._policy_last_flatten_ts = int(data.get("last_flatten_ts", 0))
        self._policy_last_action_bar = {
            str(k): int(v) for k, v in dict(data.get("last_action_bar", {})).items()
        }
        raw_last_bar = data.get("last_bar")
        self._policy_last_bar = (
            (float(raw_last_bar[0]), float(raw_last_bar[1]), float(raw_last_bar[2]),
             float(raw_last_bar[3]), int(raw_last_bar[4]))
            if isinstance(raw_last_bar, list) and len(raw_last_bar) == 5
            else None
        )
        raw_state = data.get("state", {})
        if isinstance(raw_state, dict):
            for var in self._policy_state_vars:
                if var.name not in raw_state:
                    continue
                raw_val = raw_state[var.name]
                if var.dtype is _BOOL_DT:
                    if isinstance(raw_val, bool):
                        self._policy_values[var.name] = raw_val
                elif isinstance(raw_val, int | float) and not isinstance(raw_val, bool):
                    self._policy_values[var.name] = float(raw_val)
        self._policy_active.clear()
        for raw in data.get("orders", []):
            cid = ClientOrderId(str(raw["cid"]))
            order = None
            try:
                order = self.cache.order(cid)
            except RuntimeError:
                order = None
            if order is not None and bool(getattr(order, "is_closed", False)):
                continue
            self._policy_active[cid] = _PolicyOrder(
                cid=cid,
                slot=str(raw["slot"]),
                kind=str(raw["kind"]),
                side=str(raw["side"]),
                price=float(raw["price"]),
                qty=float(raw["qty"]),
                reduce_only=bool(raw["reduce_only"]),
                filled=float(raw.get("filled", 0.0)),
                pending_cancel=bool(raw.get("pending_cancel", False)),
            )

    # --------------------------------------------------------------- facts
    def _current_ohlcv(self) -> tuple[float, float, float, float, float]:
        base_idx = self._tape.base_tf_idx
        if self._precomp.active and self._precomp.row >= 0:
            assert self._precomp.ohlcv_base is not None
            row = self._precomp.ohlcv_base[self._precomp.row]
            arr = row[self._policy_sym_idx]
        else:
            arr = self._tape.ohlcv[base_idx][self._policy_sym_idx]
        return (
            float(arr[0]),
            float(arr[1]),
            float(arr[2]),
            float(arr[3]),
            float(arr[4]),
        )

    def _market_values(self) -> dict[Any, float | bool]:
        vals: dict[Any, float | bool] = {}
        for key, sid in zip(
            self._policy_market_keys, self._plan.policy_market_slots, strict=True
        ):
            slot = self._plan.slots[sid]
            if slot.dtype is _BOOL_DT:
                vals[key] = bool(
                    self._precomp.read_bool(self._tape, sid, self._policy_sym_idx)
                )
            else:
                vals[key] = float(
                    self._precomp.read_float(self._tape, sid, self._policy_sym_idx)
                )
        return vals

    def _prepare_fill_env(self) -> PolicyEvalContext:
        env = self._policy_env
        env.market = self._market_values() if self._policy_last_bar is not None else {}
        env.qty = self._policy_qty
        env.avg_px = self._policy_avg_px
        env.entry_notional = self._policy_qty * self._policy_avg_px
        env.last_fill_ts = self._policy_last_fill_ts
        env.wallet_initial = self._policy_initial_balance
        env.wallet_realized = self._policy_realized
        env.wallet_fees = self._policy_fees
        env.wallet_funding = 0.0
        if self._policy_last_bar is not None:
            o, h, low, c, ts = self._policy_last_bar
            env.bar_open = o
            env.bar_high = h
            env.bar_low = low
            env.bar_close = c
            env.bar_close_ts = ts
            env.bar_open_ts = ts - self._policy_bar_ts_ns
        else:
            env.bar_open = math.nan
            env.bar_high = math.nan
            env.bar_low = math.nan
            env.bar_close = math.nan
            env.bar_close_ts = 0
            env.bar_open_ts = 0
        env.after_last_fill = False
        env.fill_qty = 0.0
        env.fill_px = 0.0
        env.fill_is_buy = False
        env.fill_commission = 0.0
        env.fill_ts = 0
        env.tick_size = self._policy_tick
        env.state = self._policy_values
        env.projected_qty = self._policy_qty
        env.projected_avg = self._policy_avg_px
        env.projected_entry_notional = env.entry_notional
        env.projected_price = 0.0
        return env

    def _policy_wallet_balance(self) -> float:
        return self._policy_initial_balance + self._policy_realized - self._policy_fees

    def _policy_gross_notional(self, ref_price: float) -> float:
        mark = ref_price
        if not math.isfinite(mark) or mark <= 0.0:
            mark = self._policy_last_bar[3] if self._policy_last_bar is not None else 0.0
        if not math.isfinite(mark) or mark <= 0.0:
            mark = self._policy_avg_px
        gross = abs(self._policy_qty) * mark
        for order in self._policy_active.values():
            if order.reduce_only:
                continue
            o_price = order.price if order.price > 0.0 else mark
            gross += order.remaining * o_price
        return gross

    def _policy_risk_ok(
        self, qty: float, ref_price: float, *, reduce_only: bool
    ) -> bool:
        if reduce_only:
            return self.naughty_check_new_order(
                self._policy_symbol,
                order_notional=qty * ref_price,
                current_gross_notional=self._policy_gross_notional(ref_price),
                equity=max(self._policy_wallet_balance(), 0.0),
                is_reduce_only=True,
            )
        return self.naughty_check_new_order(
            self._policy_symbol,
            order_notional=qty * ref_price,
            current_gross_notional=self._policy_gross_notional(ref_price),
            equity=max(self._policy_wallet_balance(), 0.0),
            is_reduce_only=False,
        )

    def _prepare_base_env(
        self, *, o: float, h: float, low: float, c: float, ts_event: int
    ) -> PolicyEvalContext:
        env = self._policy_env
        env.market = self._market_values()
        env.qty = self._policy_qty
        env.avg_px = self._policy_avg_px
        env.entry_notional = self._policy_qty * self._policy_avg_px
        env.last_fill_ts = self._policy_last_fill_ts
        env.wallet_initial = self._policy_initial_balance
        env.wallet_realized = self._policy_realized
        env.wallet_fees = self._policy_fees
        env.wallet_funding = 0.0
        env.bar_open = o
        env.bar_high = h
        env.bar_low = low
        env.bar_close = c
        env.bar_close_ts = ts_event
        env.bar_open_ts = ts_event - self._policy_bar_ts_ns
        env.after_last_fill = (
            self._policy_last_fill_ts == 0
            or env.bar_open_ts >= self._policy_last_fill_ts
        )
        env.fill_qty = 0.0
        env.fill_px = 0.0
        env.fill_is_buy = False
        env.fill_commission = 0.0
        env.fill_ts = 0
        env.tick_size = self._policy_tick
        env.state = self._policy_values
        env.projected_qty = self._policy_qty
        env.projected_avg = self._policy_avg_px
        env.projected_entry_notional = env.entry_notional
        env.projected_price = 0.0
        return env

    def _apply_state(self, event: str, env: PolicyEvalContext) -> None:
        snapshot = dict(self._policy_values)
        env.state = snapshot
        updates: dict[str, float | bool] = {}
        for var in self._policy_state_vars:
            expr = var.on_bar if event == "bar" else var.on_fill
            if expr is None:
                continue
            value = evaluate(expr, env)
            if var.dtype is _BOOL_DT:
                updates[var.name] = bool(value)
            else:
                updates[var.name] = float(value)
        for name, value in updates.items():
            self._policy_values[name] = value
        env.state = self._policy_values

    # ---------------------------------------------------------- evaluation
    def _quantize_price(self, raw: float) -> float | None:
        if not math.isfinite(raw) or raw <= 0.0 or self._policy_inst is None:
            return None
        try:
            px = self._policy_inst.make_price(raw)
            value = float(px.as_double())
        except Exception:
            return None
        if not math.isfinite(value) or value <= 0.0:
            return None
        return value

    def _quantize_qty(self, raw: float) -> float | None:
        if not math.isfinite(raw) or raw <= 0.0 or self._policy_inst is None:
            return None
        try:
            qty = self._policy_inst.make_qty(raw)
            value = float(qty.as_double())
        except Exception:
            return None
        if not math.isfinite(value) or value <= _QTY_EPS:
            return None
        return value

    def _effective_min_notional(self, slot_min: float | None = None) -> float:
        vals = [self._policy_min_notional, self._policy_plan.min_notional]
        if slot_min is not None:
            vals.append(float(slot_min))
        return max(0.0, *vals)

    def _passes_min(self, qty: float, price: float, slot_min: float | None) -> bool:
        if not (math.isfinite(qty) and math.isfinite(price)) or qty <= 0.0 or price <= 0.0:
            return False
        return qty * price >= self._effective_min_notional(slot_min) - 1e-12

    def _is_crossed(self, side: str, limit_price: float, close: float) -> bool:
        if not math.isfinite(close) or not math.isfinite(limit_price):
            return False
        return close <= limit_price if side == "buy" else close >= limit_price

    def _evaluate_plan(
        self,
        env: PolicyEvalContext,
        *,
        include_actions: bool = True,
        blocked_override: set[str] | None = None,
    ) -> tuple[dict[str, _RestingIntent], dict[str, _ActionIntent]]:
        plan = self._policy_plan
        blocked: set[str] = set(blocked_override) if blocked_override else set()
        actions: dict[str, _ActionIntent] = {}
        close = env.bar_close
        ref_close = close if math.isfinite(close) and close > 0.0 else 0.0
        entry_blocked = (
            self._policy_last_flatten_ts > 0
            and env.bar_close_ts > 0
            and env.bar_close_ts <= self._policy_last_flatten_ts
        )
        if include_actions:
            for item in plan.slots:
                if not isinstance(item, ActionSpec):
                    continue
                if entry_blocked and not item.reduce_only:
                    continue
                if item.name in blocked or not bool(evaluate(item.when, env)):
                    continue
                qty_raw = float(evaluate(item.qty, env))
                if item.reduce_only and item.side == "sell":
                    qty_raw = min(qty_raw, self._policy_qty)
                qty = self._quantize_qty(qty_raw)
                if qty is None:
                    continue
                ref_price = ref_close if ref_close > 0.0 else (env.avg_px or 1.0)
                if not self._passes_min(qty, ref_price, None):
                    continue
                actions[item.name] = _ActionIntent(
                    item.name, item.side, qty, item.reduce_only, ref_price
                )
                blocked.update(item.blocks)

        resting: dict[str, _RestingIntent] = {}
        for item in plan.slots:
            if isinstance(item, ActionSpec):
                continue
            if isinstance(item, SlotSpec):
                if entry_blocked and not item.reduce_only:
                    continue
                if item.name in blocked or not bool(evaluate(item.when, env)):
                    continue
                price = self._quantize_price(float(evaluate(item.price, env)))
                qty_raw = float(evaluate(item.qty, env))
                if item.reduce_only and item.side == "sell":
                    qty_raw = min(qty_raw, self._policy_qty)
                qty = self._quantize_qty(qty_raw)
                if price is None or qty is None:
                    continue
                if not self._passes_min(qty, price, item.min_notional):
                    continue
                if self._is_crossed(item.side, price, close):
                    if include_actions:
                        actions[item.name] = _ActionIntent(
                            item.name,
                            item.side,
                            qty,
                            item.reduce_only,
                            price,
                        )
                else:
                    resting[item.name] = _RestingIntent(
                        item.name, item.side, price, qty, item.reduce_only
                    )
                continue
            # LadderSpec
            if entry_blocked and not item.reduce_only:
                continue
            if item.name in blocked or not bool(evaluate(item.when, env)):
                continue
            proj_qty = self._policy_qty
            proj_notional = self._policy_qty * self._policy_avg_px
            proj_avg = self._policy_avg_px if proj_qty > _QTY_EPS else 0.0
            for level in range(item.max_levels):
                slot_name = item.slot_names()[level]
                if slot_name in blocked:
                    continue
                env.projected_qty = proj_qty
                env.projected_entry_notional = proj_notional
                env.projected_avg = proj_avg
                env.projected_price = 0.0
                if bool(evaluate(item.stop_when[level], env)):
                    break
                price = self._quantize_price(float(evaluate(item.price[level], env)))
                if price is None:
                    break
                env.projected_price = price
                qty_raw = float(evaluate(item.qty[level], env))
                if item.reduce_only and item.side == "sell":
                    qty_raw = min(qty_raw, proj_qty)
                qty = self._quantize_qty(qty_raw)
                if qty is None or not self._passes_min(qty, price, item.min_notional):
                    break
                # Ladder levels remain explicit limit orders at the projected price;
                # they are not converted into market actions when the projected price is
                # crossed. That preserves the intended limit-price execution semantics.
                resting[slot_name] = _RestingIntent(
                    slot_name, item.side, price, qty, item.reduce_only
                )
                if item.side == "buy":
                    proj_qty += qty
                    proj_notional += qty * price
                    proj_avg = proj_notional / proj_qty if proj_qty > _QTY_EPS else 0.0
                else:
                    proj_qty = max(0.0, proj_qty - qty)
                    if proj_qty <= _QTY_EPS:
                        proj_qty = 0.0
                        proj_notional = 0.0
                        proj_avg = 0.0
                    else:
                        proj_notional = proj_qty * proj_avg
        env.projected_qty = self._policy_qty
        env.projected_avg = self._policy_avg_px
        env.projected_entry_notional = self._policy_qty * self._policy_avg_px
        env.projected_price = 0.0
        self._policy_last_blocked = set(blocked)
        return resting, actions

    # ----------------------------------------------------------- reconciler
    def _active_for_slot(self, slot: str) -> _PolicyOrder | None:
        for order in self._policy_active.values():
            if order.slot == slot:
                return order
        return None

    def _request_cancel(self, order: _PolicyOrder) -> None:
        if order.pending_cancel:
            return
        order.pending_cancel = True
        try:
            self.cancel_order(order.cid)
        except Exception as exc:
            order.pending_cancel = False
            logger.warning("policy cancel request failed for %s: %s", order.cid, exc)

    def _same_order(self, order: _PolicyOrder, intent: _RestingIntent) -> bool:
        if order.kind != "limit" or order.side != intent.side:
            return False
        if bool(order.reduce_only) != bool(intent.reduce_only):
            return False
        price_tol = max(1e-9, (self._policy_tick or 0.0) * 1e-6)
        qty_tol = 1e-9
        return (
            abs(order.price - intent.price) <= price_tol
            and abs(order.remaining - intent.qty) <= qty_tol
        )

    def _cancel_reduce_only_for_increase(self) -> bool:
        """Cancel working reduce-only limits before an increase; return True if any remain."""
        for order in list(self._policy_active.values()):
            if order.reduce_only and order.kind == "limit" and not order.pending_cancel:
                self._request_cancel(order)
        return any(
            o.reduce_only and o.kind == "limit" for o in self._policy_active.values()
        )

    def _submit_limit(self, intent: _RestingIntent) -> bool:
        if self._policy_inst is None:
            return False
        active = self._active_for_slot(intent.slot)
        if active is not None:
            return False
        if intent.side == "sell" and intent.reduce_only:
            qty = min(intent.qty, self._policy_qty)
            if qty <= _QTY_EPS:
                return False
        else:
            qty = intent.qty
        if not self._policy_risk_ok(qty, intent.price, reduce_only=bool(intent.reduce_only)):
            return False
        try:
            q_obj = self._policy_inst.make_qty(qty)
            p_obj = self._policy_inst.make_price(intent.price)
        except Exception:
            return False
        q_f = float(q_obj.as_double())
        p_f = float(p_obj.as_double())
        if q_f <= _QTY_EPS or p_f <= 0.0:
            return False
        if not self._passes_min(q_f, p_f, None):
            return False
        if intent.reduce_only and intent.side == "sell" and q_f > self._policy_qty + _QTY_EPS:
            return False
        order = self.order_factory.limit(
            instrument_id=self._policy_iid,
            order_side=OrderSide.BUY if intent.side == "buy" else OrderSide.SELL,
            quantity=q_obj,
            price=p_obj,
            time_in_force=TimeInForce.GTC,
            reduce_only=bool(intent.reduce_only),
        )
        cid = order.client_order_id
        self._policy_active[cid] = _PolicyOrder(
            cid=cid,
            slot=intent.slot,
            kind="limit",
            side=intent.side,
            price=p_f,
            qty=q_f,
            reduce_only=bool(intent.reduce_only),
        )
        self.naughty_track_order_tca(
            cid,
            decision_px=p_f,
            reduce_only=bool(intent.reduce_only),
            order_context=intent.slot,
            ts_submitted=int(self.clock.timestamp_ns()),
        )
        self.submit_order(order)
        return True

    def _submit_action(self, intent: _ActionIntent, bar_ts: int) -> bool:
        if self._policy_inst is None:
            return False
        if self._active_for_slot(intent.slot) is not None:
            return False
        if self._policy_last_action_bar.get(intent.slot) == bar_ts:
            return False
        qty = intent.qty
        if intent.side == "sell" and intent.reduce_only:
            qty = min(qty, self._policy_qty)
        if qty <= _QTY_EPS:
            return False
        ref_price = intent.ref_price
        if not math.isfinite(ref_price) or ref_price <= 0.0:
            ref_price = self._policy_last_bar[3] if self._policy_last_bar is not None else 0.0
        if not math.isfinite(ref_price) or ref_price <= 0.0:
            ref_price = self._policy_avg_px
        if not self._passes_min(qty, ref_price, None):
            return False
        if not self._policy_risk_ok(qty, ref_price, reduce_only=bool(intent.reduce_only)):
            return False
        try:
            q_obj = self._policy_inst.make_qty(qty)
        except Exception:
            return False
        q_f = float(q_obj.as_double())
        if q_f <= _QTY_EPS:
            return False
        order = self.order_factory.market(
            instrument_id=self._policy_iid,
            order_side=OrderSide.BUY if intent.side == "buy" else OrderSide.SELL,
            quantity=q_obj,
            reduce_only=bool(intent.reduce_only),
        )
        cid = order.client_order_id
        self._policy_active[cid] = _PolicyOrder(
            cid=cid,
            slot=intent.slot,
            kind="action",
            side=intent.side,
            price=0.0,
            qty=q_f,
            reduce_only=bool(intent.reduce_only),
        )
        self._policy_last_action_bar[intent.slot] = bar_ts
        self.naughty_track_order_tca(
            cid,
            decision_px=ref_price,
            reduce_only=bool(intent.reduce_only),
            order_context=intent.slot,
            ts_submitted=int(self.clock.timestamp_ns()),
        )
        self.submit_order(order)
        return True

    def _reconcile(
        self,
        resting: dict[str, _RestingIntent],
        actions: dict[str, _ActionIntent],
        *,
        bar_ts: int,
        suppress_increases: bool = False,
    ) -> None:
        # Phase 1: cancel stale or economically changed resting orders. An unconfirmed
        # cancel is a barrier: never replace the same slot in the same cycle.
        cancelled_slots: set[str] = set()
        for order in list(self._policy_active.values()):
            if order.kind != "limit" or order.pending_cancel:
                continue
            desired = resting.get(order.slot)
            if desired is None or not self._same_order(order, desired):
                cancelled_slots.add(order.slot)
                self._request_cancel(order)

        reduce_rest = [v for v in resting.values() if v.reduce_only]
        reduce_actions = [v for v in actions.values() if v.reduce_only]
        inc_rest = [v for v in resting.values() if not v.reduce_only]
        inc_actions = [v for v in actions.values() if not v.reduce_only]

        # Phase 2: exposure-reducing market actions first. Any accepted reduce action
        # suppresses opposing increases in the same reconciliation cycle.
        submitted_reduce_action = False
        for intent in reduce_actions:
            if intent.slot in cancelled_slots:
                continue
            if (
                self._active_for_slot(intent.slot) is None
                and self._submit_action(intent, bar_ts)
            ):
                submitted_reduce_action = True

        if suppress_increases:
            for order in list(self._policy_active.values()):
                if not order.reduce_only and order.kind == "limit" and not order.pending_cancel:
                    self._request_cancel(order)
            for intent in reduce_rest:
                if intent.slot in cancelled_slots:
                    continue
                if self._active_for_slot(intent.slot) is None:
                    self._submit_limit(intent)
            return

        new_inc_actions = [
            v
            for v in inc_actions
            if v.slot not in cancelled_slots
            and self._active_for_slot(v.slot) is None
            and self._policy_last_action_bar.get(v.slot) != bar_ts
        ]

        # Market increases require an explicit cancel barrier for working reduce-only
        # limits. Defer until cancellation terminals are acknowledged.
        if new_inc_actions:
            if submitted_reduce_action or self._cancel_reduce_only_for_increase():
                self._policy_pending_reconcile = True
                return
            for intent in new_inc_actions:
                self._submit_action(intent, bar_ts)
            return

        if submitted_reduce_action:
            self._policy_pending_reconcile = True
            return

        # Resting increases do not conflict with resting reduce-only limits; allow both.
        for intent in inc_rest:
            if intent.slot in cancelled_slots:
                continue
            if self._active_for_slot(intent.slot) is None:
                self._submit_limit(intent)
        for intent in reduce_rest:
            if intent.slot in cancelled_slots:
                continue
            if self._active_for_slot(intent.slot) is None:
                self._submit_limit(intent)

    def _policy_run_event_reconcile(
        self,
        *,
        include_actions: bool,
        suppress_increases: bool = False,
    ) -> None:
        if (
            self._policy_reconciling
            or self._policy_last_bar is None
            or self._policy_ledger_error is not None
            or not self._policy_ensure_initialized()
        ):
            return
        o, h, low, c, ts = self._policy_last_bar
        env = self._prepare_base_env(o=o, h=h, low=low, c=c, ts_event=ts)
        blocked = None if include_actions else self._policy_last_blocked
        resting, actions = self._evaluate_plan(
            env, include_actions=include_actions, blocked_override=blocked
        )
        self._policy_reconciling = True
        try:
            self._policy_pending_reconcile = False
            self._reconcile(
                resting,
                actions,
                bar_ts=ts,
                suppress_increases=suppress_increases,
            )
        finally:
            self._policy_reconciling = False

    # -------------------------------------------------------------- bar step
    def naughty_policy_step(self, ts_event: int, *, allow_orders: bool) -> None:
        if not self._policy_ensure_initialized():
            return
        if self._policy_ledger_error is not None:
            return
        o, h, low, c, _ = self._current_ohlcv()
        if not math.isfinite(c):
            return
        self._policy_last_bar = (o, h, low, c, ts_event)
        env = self._prepare_base_env(o=o, h=h, low=low, c=c, ts_event=ts_event)
        self._apply_state("bar", env)
        if not allow_orders:
            return
        self._policy_in_bar_step = True
        try:
            env = self._prepare_base_env(o=o, h=h, low=low, c=c, ts_event=ts_event)
            resting, actions = self._evaluate_plan(env, include_actions=True)
            self._policy_reconciling = True
            try:
                self._policy_pending_reconcile = False
                self._reconcile(resting, actions, bar_ts=ts_event)
            finally:
                self._policy_reconciling = False
            if self._policy_pending_reconcile:
                # A synchronous fill or barrier request occurred while reconciling.
                self._policy_run_event_reconcile(include_actions=False)
        finally:
            self._policy_in_bar_step = False

    # --------------------------------------------------------------- events
    def on_order_filled(self, event: Any) -> None:
        super().on_order_filled(event)
        if not hasattr(self, "_policy_plan"):
            return
        if not self._policy_ensure_initialized():
            return
        self._handle_policy_fill(event)

    def _handle_policy_fill(self, event: Any) -> None:
        event_iid = getattr(event, "instrument_id", None)
        if event_iid is not None and str(event_iid) != str(self._policy_iid):
            return
        fill_qty = _as_float(getattr(event, "last_qty", None), 0.0)
        fill_px = _as_float(getattr(event, "last_px", None), 0.0)
        if fill_qty <= 0.0 or fill_px <= 0.0:
            return
        is_buy = bool(getattr(event, "is_buy", False))
        commission = _as_float(getattr(event, "commission", None), 0.0)
        cid = getattr(event, "client_order_id", None)
        meta = self._policy_active.get(cid)
        prev_qty = self._policy_qty
        if is_buy:
            new_qty = prev_qty + fill_qty
            if new_qty > _QTY_EPS:
                self._policy_avg_px = (
                    prev_qty * self._policy_avg_px + fill_qty * fill_px
                ) / new_qty
            self._policy_qty = new_qty
        else:
            sell_qty = min(fill_qty, prev_qty) if prev_qty > 0.0 else 0.0
            self._policy_realized += (fill_px - self._policy_avg_px) * sell_qty
            new_qty = max(0.0, prev_qty - fill_qty)
            self._policy_qty = new_qty
            if new_qty <= _QTY_EPS:
                self._policy_qty = 0.0
                self._policy_avg_px = 0.0
        self._policy_fees += commission
        self._policy_last_fill_ts = int(getattr(event, "ts_event", 0))
        if meta is not None:
            meta.filled += fill_qty
            if meta.remaining <= _QTY_EPS:
                self._policy_active.pop(cid, None)
        # Position increases invalidate working reduce-only leaves before Nautilus can
        # resize them upward; they will be re-evaluated on a later event/bar.
        if is_buy and self._policy_qty > prev_qty + _QTY_EPS:
            for order in list(self._policy_active.values()):
                if order.reduce_only and not order.pending_cancel:
                    self._request_cancel(order)
        flattened = prev_qty > _QTY_EPS and self._policy_qty <= _QTY_EPS
        if flattened:
            self._policy_last_flatten_ts = int(getattr(event, "ts_event", 0))
            # Never let a resting buy ladder reopen a position that just went flat.
            for order in list(self._policy_active.values()):
                if not order.reduce_only and not order.pending_cancel:
                    self._request_cancel(order)
        env = self._prepare_fill_env()
        env.fill_qty = fill_qty
        env.fill_px = fill_px
        env.fill_is_buy = is_buy
        env.fill_commission = commission
        env.fill_ts = self._policy_last_fill_ts
        self._apply_state("fill", env)
        if self._policy_reconciling:
            self._policy_fill_during_reconcile = True
            self._policy_pending_reconcile = True
            return
        if (
            self._policy_plan.fill_reconcile == "after_bar_action"
            and self._policy_last_bar is not None
        ):
            self._policy_run_event_reconcile(
                include_actions=False, suppress_increases=flattened
            )
        else:
            self._policy_pending_reconcile = True

    def _handle_terminal_nonfill_order(
        self,
        cid: Any,
        inst_id: Any,
        *,
        is_rejected: bool = False,
        reason: str = "",
    ) -> None:
        self._policy_active.pop(cid, None)
        super()._handle_terminal_nonfill_order(
            cid, inst_id, is_rejected=is_rejected, reason=reason
        )
        if (
            hasattr(self, "_policy_plan")
            and not self._policy_reconciling
            and self._policy_ledger_error is None
        ):
            self._policy_run_event_reconcile(include_actions=True)

    def on_order_cancel_rejected(self, event: Any) -> None:
        cid = getattr(event, "client_order_id", None)
        meta = self._policy_active.get(cid)
        if meta is not None:
            meta.pending_cancel = False
        super().on_order_cancel_rejected(event)

    def on_order_updated(self, event: Any) -> None:
        super().on_order_updated(event)
        if not hasattr(self, "_policy_plan"):
            return
        cid = getattr(event, "client_order_id", None)
        if cid is None:
            return
        meta = self._policy_active.get(cid)
        if meta is None:
            return
        try:
            order = self.cache.order(cid)
        except RuntimeError:
            order = None
        if order is None:
            return
        try:
            qty = float(order.quantity.as_double())
            filled = float(order.filled_qty.as_double())
            if qty > _QTY_EPS:
                meta.qty = qty
            meta.filled = filled
            leaves = getattr(order, "leaves_qty", None)
            if leaves is not None and float(leaves.as_double()) <= _QTY_EPS:
                self._policy_active.pop(cid, None)
        except Exception:
            return

    def _submit_emergency_close(
        self,
        *,
        idx: int,
        sym: str,
        iid: Any,
        net_pos: Any,
        net_f: float,
        reason: str,
    ) -> dict[str, Any] | None:
        del idx, net_pos
        if self._policy_inst is None:
            return None
        try:
            qty = self._policy_inst.make_qty(abs(net_f))
        except Exception:
            return None
        if float(qty.as_double()) <= _QTY_EPS:
            return None
        order = self.order_factory.market(
            instrument_id=iid,
            order_side=OrderSide.SELL if net_f > 0.0 else OrderSide.BUY,
            quantity=qty,
            reduce_only=True,
        )
        cid = order.client_order_id
        self.submit_order(order)
        return {
            "symbol": sym,
            "instrument_id": str(iid),
            "side": "SELL" if net_f > 0.0 else "BUY",
            "qty": abs(net_f),
            "client_order_id": str(cid),
            "reduce_only": True,
            "reason": reason,
        }
