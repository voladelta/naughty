"""Declarative position-policy runtime (Mode C) for fill-aware strategies.

The policy itself is an immutable ``OrderPlan``. This runtime owns only explicit,
checkpointed execution state and translates evaluated intents into Nautilus orders
through a small non-reentrant slot reconciler.
"""

from __future__ import annotations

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
        self._policy_active: dict[Any, _PolicyOrder] = {}
        self._policy_last_action_bar: dict[str, int] = {}
        self._policy_env = PolicyEvalContext()
        self._policy_last_bar: tuple[float, float, float, float, int] | None = None
        self._policy_reconciling = False
        self._policy_in_bar_step = False
        self._policy_fill_during_reconcile = False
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
        self._policy_active.clear()
        self._policy_last_action_bar.clear()
        self._policy_last_bar = None
        self._policy_reconciling = False
        self._policy_in_bar_step = False
        self._policy_fill_during_reconcile = False

    def _policy_ensure_initialized(self) -> bool:
        if self._policy_initialized:
            return True
        if self._policy_inst is None:
            try:
                self._policy_inst = self.cache.instrument(self._policy_iid)
            except RuntimeError:
                return False
        if self._policy_inst is None:
            return False
        price_inc = getattr(self._policy_inst, "price_increment", None)
        self._policy_tick = _as_float(price_inc, 0.0)
        mn = getattr(self._policy_inst, "min_notional", None)
        self._policy_min_notional = _as_float(mn, 0.0)
        eq = float(self.naughty_current_equity())
        if not math.isfinite(eq) or eq <= 0.0:
            return False
        self._policy_initial_balance = eq
        # Recover a pre-existing position only when no checkpoint supplied one. Fresh
        # backtests are flat; this keeps the ledger auditable on a cold live start.
        try:
            net = float(self.portfolio.net_position(self._policy_iid))
        except RuntimeError:
            net = 0.0
        if abs(net) > _QTY_EPS:
            avg = 0.0
            try:
                open_pos = self.cache.positions_open(
                    instrument_id=self._policy_iid, strategy_id=self.strategy_id
                )
                if open_pos:
                    avg = float(open_pos[0].avg_px_open)
            except RuntimeError:
                pass
            self._policy_qty = abs(net)
            self._policy_avg_px = avg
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

    def naughty_policy_save_state(self) -> bytes:
        return self._policy_save_state()

    def naughty_policy_load_state(self, payload: bytes) -> None:
        if not payload:
            return
        data = json.loads(payload.decode())
        self._policy_initialized = bool(data.get("initialized", False))
        self._policy_initial_balance = float(data.get("initial_balance", 0.0))
        self._policy_realized = float(data.get("realized", 0.0))
        self._policy_fees = float(data.get("fees", 0.0))
        self._policy_qty = float(data.get("qty", 0.0))
        self._policy_avg_px = float(data.get("avg_px", 0.0))
        self._policy_last_fill_ts = int(data.get("last_fill_ts", 0))
        raw_state = data.get("state", {})
        if isinstance(raw_state, dict):
            for name in self._policy_state_names:
                if name in raw_state:
                    self._policy_values[name] = raw_state[name]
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
        self, env: PolicyEvalContext
    ) -> tuple[dict[str, _RestingIntent], dict[str, _ActionIntent]]:
        plan = self._policy_plan
        blocked: set[str] = set()
        action_hits: set[str] = set()
        for item in plan.slots:
            if isinstance(item, ActionSpec):
                if item.name in blocked:
                    continue
                if bool(evaluate(item.when, env)):
                    action_hits.add(item.name)
                    blocked.update(item.blocks)

        resting: dict[str, _RestingIntent] = {}
        actions: dict[str, _ActionIntent] = {}
        close = env.bar_close
        for item in plan.slots:
            if isinstance(item, ActionSpec):
                if item.name not in action_hits:
                    continue
                qty_raw = float(evaluate(item.qty, env))
                qty = self._quantize_qty(qty_raw)
                if qty is None:
                    continue
                if item.reduce_only and item.side == "sell":
                    qty = min(qty, self._policy_qty)
                    if qty <= _QTY_EPS:
                        continue
                actions[item.name] = _ActionIntent(
                    item.name, item.side, qty, item.reduce_only
                )
                continue
            if isinstance(item, SlotSpec):
                if item.name in blocked or not bool(evaluate(item.when, env)):
                    continue
                price = self._quantize_price(float(evaluate(item.price, env)))
                qty = self._quantize_qty(float(evaluate(item.qty, env)))
                if price is None or qty is None:
                    continue
                if item.reduce_only and item.side == "sell":
                    qty = min(qty, self._policy_qty)
                    if qty <= _QTY_EPS:
                        continue
                if not self._passes_min(qty, price, item.min_notional):
                    continue
                if self._is_crossed(item.side, price, close):
                    actions[item.name] = _ActionIntent(
                        item.name, item.side, qty, item.reduce_only
                    )
                else:
                    resting[item.name] = _RestingIntent(
                        item.name, item.side, price, qty, item.reduce_only
                    )
                continue
            else:  # noqa: RET507 - remaining static item alternative is LadderSpec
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
                    price = self._quantize_price(
                        float(evaluate(item.price[level], env))
                    )
                    if price is None:
                        break
                    env.projected_price = price
                    qty = self._quantize_qty(float(evaluate(item.qty[level], env)))
                    if qty is None or not self._passes_min(qty, price, item.min_notional):
                        break
                    if item.reduce_only and item.side == "sell":
                        qty = min(qty, proj_qty)
                        if qty <= _QTY_EPS:
                            break
                    if self._is_crossed(item.side, price, close):
                        actions[slot_name] = _ActionIntent(
                            slot_name, item.side, qty, item.reduce_only
                        )
                    else:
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
                continue
        env.projected_qty = self._policy_qty
        env.projected_avg = self._policy_avg_px
        env.projected_entry_notional = self._policy_qty * self._policy_avg_px
        env.projected_price = 0.0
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
        """Cancel working reduce-only limits before an increase; return True if still live."""
        for order in list(self._policy_active.values()):
            if order.reduce_only and order.kind == "limit" and not order.pending_cancel:
                self._request_cancel(order)
        return any(
            o.reduce_only and o.kind == "limit" and o.cid in self._policy_active
            for o in list(self._policy_active.values())
        )

    def _submit_limit(self, intent: _RestingIntent) -> bool:
        if self._policy_inst is None:
            return False
        active = self._active_for_slot(intent.slot)
        if active is not None:
            return False
        if not intent.reduce_only and not self.naughty_can_open_positions():
            return False
        if intent.side == "sell" and intent.reduce_only:
            qty = min(intent.qty, self._policy_qty)
            if qty <= _QTY_EPS:
                return False
        else:
            qty = intent.qty
        try:
            q_obj = self._policy_inst.make_qty(qty)
            p_obj = self._policy_inst.make_price(intent.price)
        except Exception:
            return False
        q_f = float(q_obj.as_double())
        p_f = float(p_obj.as_double())
        if q_f <= _QTY_EPS or p_f <= 0.0:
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
        self.submit_order(order)
        return True

    def _submit_action(self, intent: _ActionIntent, bar_ts: int) -> bool:
        if self._policy_inst is None:
            return False
        if self._active_for_slot(intent.slot) is not None:
            return False
        if self._policy_last_action_bar.get(intent.slot) == bar_ts:
            return False
        if not intent.reduce_only and not self.naughty_can_open_positions():
            return False
        qty = intent.qty
        if intent.side == "sell" and intent.reduce_only:
            qty = min(qty, self._policy_qty)
        if qty <= _QTY_EPS:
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
        self.submit_order(order)
        return True

    def _reconcile(
        self,
        resting: dict[str, _RestingIntent],
        actions: dict[str, _ActionIntent],
        *,
        bar_ts: int,
    ) -> None:
        # Phase 1: cancel stale or economically changed resting orders. A slot with an
        # unconfirmed cancel is not replaced in the same cycle (explicit barrier).
        cancelled_slots: set[str] = set()
        for order in list(self._policy_active.values()):
            if order.kind != "limit" or order.pending_cancel:
                continue
            desired = resting.get(order.slot)
            if desired is None or not self._same_order(order, desired):
                cancelled_slots.add(order.slot)
                self._request_cancel(order)

        # Phase 2: exposure-reducing market actions first.
        reduce_rest = [v for v in resting.values() if v.reduce_only]
        reduce_actions = [v for v in actions.values() if v.reduce_only]
        for intent in reduce_actions:
            if intent.slot in cancelled_slots:
                continue
            if self._submit_action(intent, bar_ts) and self._policy_fill_during_reconcile:
                return

        # Phase 3: exposure-increasing orders. Issue cancellation requests for
        # working reduce-only limits before submitting an increase, and suppress
        # reduce-only resting re-submission while the increase is being dispatched.
        # Pending-cancel generations remain tracked for late fills.
        inc_rest = [v for v in resting.values() if not v.reduce_only]
        inc_actions = [v for v in actions.values() if not v.reduce_only]
        has_inc = bool(inc_rest or inc_actions)
        if has_inc:
            self._cancel_reduce_only_for_increase()
        if not has_inc:
            for intent in reduce_rest:
                if intent.slot in cancelled_slots:
                    continue
                if self._active_for_slot(intent.slot) is None:
                    self._submit_limit(intent)
        for intent in inc_rest:
            if intent.slot in cancelled_slots:
                continue
            if self._active_for_slot(intent.slot) is None:
                self._submit_limit(intent)
        for intent in inc_actions:
            if intent.slot in cancelled_slots:
                continue
            if self._submit_action(intent, bar_ts) and self._policy_fill_during_reconcile:
                return

    def _policy_cycle_ready(self, cycle: int) -> bool:
        if cycle == 0:
            return True
        return bool(
            self._policy_fill_during_reconcile
            and self._policy_plan.fill_reconcile == "after_bar_action"
        )

    def _policy_has_pending_fill_feedback(self) -> bool:
        return bool(self._policy_fill_during_reconcile)

    # -------------------------------------------------------------- bar step
    def naughty_policy_step(self, ts_event: int, *, allow_orders: bool) -> None:
        if not self._policy_ensure_initialized():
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
            for cycle in range(2):
                if not self._policy_cycle_ready(cycle):
                    break
                self._policy_fill_during_reconcile = False
                env = self._prepare_base_env(o=o, h=h, low=low, c=c, ts_event=ts_event)
                resting, actions = self._evaluate_plan(env)
                self._policy_reconciling = True
                try:
                    self._reconcile(resting, actions, bar_ts=ts_event)
                finally:
                    self._policy_reconciling = False
                if not self._policy_has_pending_fill_feedback():
                    break
            self._policy_fill_during_reconcile = False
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
        fill_qty = _as_float(getattr(event, "last_qty", None), 0.0)
        fill_px = _as_float(getattr(event, "last_px", None), 0.0)
        if fill_qty <= 0.0 or fill_px <= 0.0:
            return
        is_buy = bool(getattr(event, "is_buy", False))
        commission = abs(_as_float(getattr(event, "commission", None), 0.0))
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
        # A long increase invalidates any working reduce-only leaves before Nautilus
        # can resize them upward; they will be re-evaluated on a later event.
        if is_buy and self._policy_qty > prev_qty + _QTY_EPS:
            for order in list(self._policy_active.values()):
                if order.reduce_only and not order.pending_cancel:
                    self._request_cancel(order)
        env = self._policy_env
        if self._policy_last_bar is not None:
            o, h, low_px, c, ts = self._policy_last_bar
            self._prepare_base_env(o=o, h=h, low=low_px, c=c, ts_event=ts)
        env.fill_qty = fill_qty
        env.fill_px = fill_px
        env.fill_is_buy = is_buy
        env.fill_commission = commission
        env.fill_ts = self._policy_last_fill_ts
        self._apply_state("fill", env)
        if self._policy_reconciling and self._policy_in_bar_step:
            self._policy_fill_during_reconcile = True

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

    def on_order_cancel_rejected(self, event: Any) -> None:
        cid = getattr(event, "client_order_id", None)
        meta = self._policy_active.get(cid)
        if meta is not None:
            meta.pending_cancel = False
        super().on_order_cancel_rejected(event)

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
