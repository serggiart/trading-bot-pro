"""Alpaca limit-only execution client with SQLite audit logging."""

from __future__ import annotations

import os
import uuid
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    ReplaceOrderRequest,
    StopLimitOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from src.execution.models import (
    AccountSnapshot,
    ExecutionConfig,
    ExecutionOrderResult,
    ManagedPosition,
    ensure_ny_datetime,
)
from src.guardian import PortfolioPosition
from src.storage import TradingAuditStore


def _to_float(value: Any, default: float = 0.0) -> float:
    """Safely coerce numeric or string broker fields into float."""
    if value is None or value == "":
        return default
    return float(value)


def _resolve_paper_mode(
    paper: bool | None,
    config: ExecutionConfig | None,
) -> bool:
    """Resolve paper-trading mode defaulting to True unless explicitly disabled."""
    if paper is not None:
        return bool(paper)
    env_value = os.getenv("ALPACA_PAPER")
    if env_value is not None and env_value.strip() != "":
        return env_value.strip().lower() not in {"false", "0"}
    if config is not None:
        return bool(config.paper)
    return True


def _extract_broker_status(broker_order: Any, default: str = "submitted") -> str:
    """Normalize an Alpaca order status enum or string to lowercase."""
    raw_status = getattr(broker_order, "status", None)
    if raw_status is None:
        return default
    value = getattr(raw_status, "value", raw_status)
    text = str(value).strip().lower()
    return text or default


_FILLED_ORDER_STATUSES = frozenset({"filled", "partially_filled"})


def _extract_stop_leg_id(broker_order: Any) -> str | None:
    """Extract child stop-loss order ID from an Alpaca OTO/Bracket order if returned."""
    legs = getattr(broker_order, "legs", None)
    if not legs:
        return None
    for leg in legs:
        type_val = str(
            getattr(
                getattr(leg, "order_type", getattr(leg, "type", "")),
                "value",
                getattr(leg, "order_type", getattr(leg, "type", "")),
            )
        ).lower()
        if "stop" in type_val:
            raw_id = getattr(leg, "id", None)
            if raw_id is not None:
                return str(raw_id)
    return None


def _generate_client_order_id(prefix: str, symbol: str) -> str:
    """Build a unique client_order_id stamped in America/New_York."""
    timestamp = ensure_ny_datetime().strftime("%Y%m%d%H%M%S")
    return f"{prefix}-{symbol}-{timestamp}-{uuid.uuid4().hex[:8]}"


def calculate_limit_buy_price(
    ask_price: float,
    slippage_tolerance_pct: float = 0.001,
) -> float:
    """Compute a capped limit buy price above the Ask to control entry slippage."""
    if ask_price <= 0:
        raise ValueError("ask_price must be positive")
    if slippage_tolerance_pct < 0:
        raise ValueError("slippage_tolerance_pct must be non-negative")
    return round(ask_price * (1.0 + slippage_tolerance_pct), 2)


def calculate_limit_sell_price(
    reference_price: float,
    slippage_pct: float = 0.003,
) -> float:
    """Compute a protective limit sell price below the reference/bid price."""
    if reference_price <= 0:
        raise ValueError("reference_price must be positive")
    if not 0 <= slippage_pct < 1.0:
        raise ValueError("slippage_pct must be in [0, 1.0)")
    return max(0.01, round(reference_price * (1.0 - slippage_pct), 2))


class AlpacaExecutionClient:
    """Limit-order execution wrapper around Alpaca's TradingClient."""

    def __init__(
        self,
        audit_store: TradingAuditStore | None = None,
        trading_client: Any | None = None,
        config: ExecutionConfig | None = None,
        api_key: str | None = None,
        secret_key: str | None = None,
        paper: bool | None = None,
    ) -> None:
        base_config = config or ExecutionConfig()
        resolved_paper = _resolve_paper_mode(paper, config)
        self.config = replace(base_config, paper=resolved_paper)
        self.paper = resolved_paper
        self.audit_store = audit_store
        self.last_broker_closed_positions: list[dict[str, Any]] = []

        self._api_key = api_key if api_key is not None else os.getenv("ALPACA_API_KEY")
        self._secret_key = (
            secret_key if secret_key is not None else os.getenv("ALPACA_SECRET_KEY")
        )

        if trading_client is not None:
            self._trading_client: Any | None = trading_client
        elif self._api_key and self._secret_key:
            self._trading_client = TradingClient(
                api_key=self._api_key,
                secret_key=self._secret_key,
                paper=self.paper,
            )
        else:
            self._trading_client = None

    @property
    def trading_client(self) -> Any | None:
        """Return the underlying Alpaca TradingClient instance if initialized."""
        return self._trading_client

    def _require_trading_client(self) -> Any:
        """Return or initialize the broker TradingClient for live/paper submission."""
        if self._trading_client is None:
            self._trading_client = TradingClient(
                api_key=self._api_key,
                secret_key=self._secret_key,
                paper=self.paper,
            )
        return self._trading_client

    def _log_audit_order(
        self,
        client_order_id: str,
        symbol: str,
        side: str,
        qty: float,
        limit_price: float,
        stop_price: float | None,
        status: str,
        broker_order_id: str | None,
        metadata: dict[str, Any],
    ) -> None:
        """Record an order entry in SQLite audit store when configured."""
        if self.audit_store is None:
            return
        self.audit_store.log_order(
            client_order_id=client_order_id,
            symbol=symbol,
            side=side,
            qty=qty,
            order_type="limit",
            limit_price=limit_price,
            stop_price=stop_price,
            status=status,
            broker_order_id=broker_order_id,
            metadata=metadata,
            created_at=ensure_ny_datetime(),
        )

    def submit_limit_buy(
        self,
        symbol: str,
        qty: float,
        ask_price: float,
        stop_loss_price: float,
        take_profit_price: float | None = None,
        client_order_id: str | None = None,
        dry_run: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionOrderResult:
        """Submit an OTO or Bracket limit buy order with a mandatory attached stop-loss."""
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must be a non-empty string")
        if qty <= 0:
            raise ValueError("qty must be positive")
        if ask_price <= 0:
            raise ValueError("ask_price must be positive")

        limit_price = calculate_limit_buy_price(
            ask_price=ask_price,
            slippage_tolerance_pct=self.config.slippage_tolerance_pct,
        )
        rounded_stop = round(stop_loss_price, 2)
        if not (0 < stop_loss_price < limit_price and 0 < rounded_stop < limit_price):
            raise ValueError(
                f"stop_loss_price ({stop_loss_price}) must satisfy 0 < stop_loss_price < limit_price ({limit_price})"
            )

        stop_loss = StopLossRequest(stop_price=rounded_stop)
        resolved_client_id = (
            client_order_id.strip()
            if client_order_id is not None and client_order_id.strip()
            else _generate_client_order_id("buy", normalized_symbol)
        )

        is_fractional = abs(float(qty) - round(float(qty))) > 1e-6
        if is_fractional:
            rounded_tp = (
                round(take_profit_price, 2)
                if take_profit_price is not None and round(take_profit_price, 2) > limit_price
                else None
            )
            order_class = OrderClass.SIMPLE
            order_request = LimitOrderRequest(
                symbol=normalized_symbol,
                qty=round(float(qty), 4),
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                limit_price=limit_price,
                client_order_id=resolved_client_id,
            )
        elif take_profit_price is not None:
            rounded_tp = round(take_profit_price, 2)
            if rounded_tp <= limit_price:
                raise ValueError(
                    f"take_profit_price ({take_profit_price}) must be greater than limit_price ({limit_price})"
                )
            order_class = OrderClass.BRACKET
            order_request = LimitOrderRequest(
                symbol=normalized_symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                limit_price=limit_price,
                order_class=order_class,
                stop_loss=stop_loss,
                take_profit=TakeProfitRequest(limit_price=rounded_tp),
                client_order_id=resolved_client_id,
            )
        else:
            rounded_tp = None
            order_class = OrderClass.OTO
            order_request = LimitOrderRequest(
                symbol=normalized_symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                limit_price=limit_price,
                order_class=order_class,
                stop_loss=stop_loss,
                client_order_id=resolved_client_id,
            )

        audit_metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        audit_metadata.update(
            {
                "paper": self.paper,
                "dry_run": dry_run,
                "order_class": order_class.value,
                "ask_price": ask_price,
            }
        )
        if rounded_tp is not None:
            audit_metadata["take_profit_price"] = rounded_tp

        if dry_run:
            self._log_audit_order(
                client_order_id=resolved_client_id,
                symbol=normalized_symbol,
                side="BUY",
                qty=qty,
                limit_price=limit_price,
                stop_price=rounded_stop,
                status="dry_run",
                broker_order_id=None,
                metadata=audit_metadata,
            )
            return ExecutionOrderResult(
                submitted=False,
                client_order_id=resolved_client_id,
                broker_order_id=None,
                symbol=normalized_symbol,
                side="BUY",
                qty=qty,
                limit_price=limit_price,
                stop_price=rounded_stop,
                order_type="limit",
                status="dry_run",
                reason="Dry run enabled; order not sent to broker",
            )

        broker_order = self._require_trading_client().submit_order(
            order_data=order_request
        )
        raw_broker_id = getattr(broker_order, "id", None)
        broker_order_id = str(raw_broker_id) if raw_broker_id is not None else None
        status = _extract_broker_status(broker_order, default="submitted")

        self._log_audit_order(
            client_order_id=resolved_client_id,
            symbol=normalized_symbol,
            side="BUY",
            qty=qty,
            limit_price=limit_price,
            stop_price=rounded_stop,
            status=status,
            broker_order_id=broker_order_id,
            metadata=audit_metadata,
        )
        if self.audit_store is not None and status in _FILLED_ORDER_STATUSES:
            raw_atr = audit_metadata.get("atr_14")
            resolved_atr = (
                float(raw_atr)
                if isinstance(raw_atr, (int, float)) and raw_atr > 0
                else max(
                    0.0,
                    (limit_price - rounded_stop) / self.config.trailing_atr_multiplier,
                )
            )
            self.audit_store.upsert_position_state(
                symbol=normalized_symbol,
                qty=qty,
                entry_price=limit_price,
                current_stop_price=rounded_stop,
                atr_14=resolved_atr,
                opened_at=ensure_ny_datetime(),
                highest_price=limit_price,
                stop_order_id=_extract_stop_leg_id(broker_order),
                client_order_id=resolved_client_id,
            )
        return ExecutionOrderResult(
            submitted=True,
            client_order_id=resolved_client_id,
            broker_order_id=broker_order_id,
            symbol=normalized_symbol,
            side="BUY",
            qty=qty,
            limit_price=limit_price,
            stop_price=rounded_stop,
            order_type="limit",
            status=status,
            reason="",
        )

    def cancel_open_orders_for_symbol(
        self,
        symbol: str,
        dry_run: bool = False,
    ) -> list[str]:
        """Cancel all open broker orders (e.g., BRACKET/OTO child legs) for a symbol."""
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must be a non-empty string")
        if dry_run or self._trading_client is None:
            return []

        get_orders_fn = getattr(self._trading_client, "get_orders", None)
        cancel_fn = getattr(self._trading_client, "cancel_order_by_id", None)
        if not callable(get_orders_fn) or not callable(cancel_fn):
            return []

        open_orders = (
            get_orders_fn(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)) or []
        )
        cancelled_ids: list[str] = []
        for order in open_orders:
            order_symbol = str(getattr(order, "symbol", "") or "").strip().upper()
            if order_symbol != normalized_symbol:
                continue
            raw_id = getattr(order, "id", None)
            if raw_id is None:
                continue
            order_id = str(raw_id)
            cancel_fn(order_id)
            cancelled_ids.append(order_id)
        return cancelled_ids

    def submit_limit_sell(
        self,
        symbol: str,
        qty: float,
        reference_price: float,
        slippage_pct: float | None = None,
        client_order_id: str | None = None,
        dry_run: bool = False,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
        cancel_existing_orders: bool = True,
    ) -> ExecutionOrderResult:
        """Submit a LimitOrderRequest sell order with protective downward slippage collar."""
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must be a non-empty string")
        if qty <= 0:
            raise ValueError("qty must be positive")
        if reference_price <= 0:
            raise ValueError("reference_price must be positive")

        effective_slippage = (
            self.config.exit_slippage_pct if slippage_pct is None else slippage_pct
        )
        limit_price = calculate_limit_sell_price(
            reference_price=reference_price,
            slippage_pct=effective_slippage,
        )
        resolved_client_id = (
            client_order_id.strip()
            if client_order_id is not None and client_order_id.strip()
            else _generate_client_order_id("sell", normalized_symbol)
        )

        order_request = LimitOrderRequest(
            symbol=normalized_symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price,
            client_order_id=resolved_client_id,
        )

        audit_metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        audit_metadata.update(
            {
                "paper": self.paper,
                "dry_run": dry_run,
                "reference_price": reference_price,
                "slippage_pct": effective_slippage,
            }
        )
        if reason:
            audit_metadata["reason"] = reason

        if dry_run:
            self._log_audit_order(
                client_order_id=resolved_client_id,
                symbol=normalized_symbol,
                side="SELL",
                qty=qty,
                limit_price=limit_price,
                stop_price=None,
                status="dry_run",
                broker_order_id=None,
                metadata=audit_metadata,
            )
            return ExecutionOrderResult(
                submitted=False,
                client_order_id=resolved_client_id,
                broker_order_id=None,
                symbol=normalized_symbol,
                side="SELL",
                qty=qty,
                limit_price=limit_price,
                stop_price=None,
                order_type="limit",
                status="dry_run",
                reason=reason or "Dry run enabled; sell order not sent to broker",
            )

        cancelled_order_ids: list[str] = []
        if cancel_existing_orders:
            cancelled_order_ids = self.cancel_open_orders_for_symbol(
                normalized_symbol,
                dry_run=dry_run,
            )
        if cancelled_order_ids:
            audit_metadata["cancelled_open_order_ids"] = cancelled_order_ids

        client = self._require_trading_client()
        broker_order = None
        for attempt in range(10):
            try:
                broker_order = client.submit_order(order_data=order_request)
                break
            except Exception as exc:
                err_lower = str(exc).lower()
                is_held_race = (
                    attempt < 9
                    and type(client) is TradingClient
                    and (
                        "held_for_orders" in err_lower
                        or "insufficient qty" in err_lower
                    )
                )
                if not is_held_race:
                    raise
                import time

                time.sleep(0.5 + 0.25 * attempt)
        raw_broker_id = getattr(broker_order, "id", None)
        broker_order_id = str(raw_broker_id) if raw_broker_id is not None else None
        status = _extract_broker_status(broker_order, default="submitted")

        self._log_audit_order(
            client_order_id=resolved_client_id,
            symbol=normalized_symbol,
            side="SELL",
            qty=qty,
            limit_price=limit_price,
            stop_price=None,
            status=status,
            broker_order_id=broker_order_id,
            metadata=audit_metadata,
        )
        if self.audit_store is not None and status == "filled":
            self.audit_store.delete_position_state(normalized_symbol)
        return ExecutionOrderResult(
            submitted=True,
            client_order_id=resolved_client_id,
            broker_order_id=broker_order_id,
            symbol=normalized_symbol,
            side="SELL",
            qty=qty,
            limit_price=limit_price,
            stop_price=None,
            order_type="limit",
            status=status,
            reason=reason,
        )

    def submit_protective_stop_limit(
        self,
        symbol: str,
        qty: float,
        stop_price: float,
        dry_run: bool = False,
        client_order_id: str | None = None,
    ) -> ExecutionOrderResult:
        """Submit a GTC Stop-Limit sell order to protect an open swing position overnight."""
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must be a non-empty string")
        if qty <= 0:
            raise ValueError("qty must be positive")
        if stop_price <= 0:
            raise ValueError("stop_price must be positive")

        rounded_stop = round(stop_price, 2)
        limit_price = calculate_limit_sell_price(
            reference_price=rounded_stop,
            slippage_pct=self.config.exit_slippage_pct,
        )
        resolved_client_id = (
            client_order_id.strip()
            if client_order_id is not None and client_order_id.strip()
            else _generate_client_order_id("stop", normalized_symbol)
        )
        audit_metadata: dict[str, Any] = {
            "paper": self.paper,
            "dry_run": dry_run,
            "order_class": "protective_stop_limit",
            "time_in_force": TimeInForce.GTC.value,
        }

        if dry_run:
            return ExecutionOrderResult(
                submitted=False,
                client_order_id=resolved_client_id,
                broker_order_id=None,
                symbol=normalized_symbol,
                side="SELL",
                qty=qty,
                limit_price=limit_price,
                stop_price=rounded_stop,
                order_type="stop_limit",
                status="dry_run",
                reason="Dry run enabled; protective stop not sent to broker",
            )

        stop_request = StopLimitOrderRequest(
            symbol=normalized_symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=rounded_stop,
            limit_price=limit_price,
            client_order_id=resolved_client_id,
        )
        broker_order = self._require_trading_client().submit_order(order_data=stop_request)
        raw_broker_id = getattr(broker_order, "id", None)
        broker_order_id = str(raw_broker_id) if raw_broker_id is not None else None
        status = _extract_broker_status(broker_order, default="submitted")

        self._log_audit_order(
            client_order_id=resolved_client_id,
            symbol=normalized_symbol,
            side="SELL",
            qty=qty,
            limit_price=limit_price,
            stop_price=rounded_stop,
            status=status,
            broker_order_id=broker_order_id,
            metadata=audit_metadata,
        )
        return ExecutionOrderResult(
            submitted=True,
            client_order_id=resolved_client_id,
            broker_order_id=broker_order_id,
            symbol=normalized_symbol,
            side="SELL",
            qty=qty,
            limit_price=limit_price,
            stop_price=rounded_stop,
            order_type="stop_limit",
            status=status,
            reason="Attached GTC protective stop-limit order",
        )

    def update_stop_order(
        self,
        stop_order_id: str,
        new_stop_price: float,
        dry_run: bool = False,
    ) -> str | bool:
        """Replace an active stop or stop-limit order price on the broker when not in dry_run.

        Returns the new broker order ID string when Alpaca returns a replaced order UUID,
        True when replacement succeeded without a concrete ID, or False in dry_run mode.
        """
        cleaned_order_id = stop_order_id.strip()
        if not cleaned_order_id:
            raise ValueError("stop_order_id must be a non-empty string")
        if new_stop_price <= 0:
            raise ValueError("new_stop_price must be positive")

        if dry_run:
            return False

        def _resolve_replaced_id(replaced_order: Any) -> str | bool:
            raw_id = getattr(replaced_order, "id", None)
            if isinstance(raw_id, (str, uuid.UUID)):
                cleaned = str(raw_id).strip()
                if cleaned:
                    return cleaned
            return True

        rounded_stop = round(new_stop_price, 2)
        trading_client = self._require_trading_client()
        is_stop_limit = False
        if type(trading_client) is TradingClient:
            try:
                existing = trading_client.get_order_by_id(cleaned_order_id)
                raw_type = getattr(existing, "type", getattr(existing, "order_type", ""))
                type_val = str(getattr(raw_type, "value", raw_type)).lower()
                is_stop_limit = "stop_limit" in type_val
            except Exception:
                is_stop_limit = False

        if is_stop_limit:
            limit_price = calculate_limit_sell_price(
                reference_price=rounded_stop,
                slippage_pct=self.config.exit_slippage_pct,
            )
            replaced = trading_client.replace_order_by_id(
                order_id=cleaned_order_id,
                order_data=ReplaceOrderRequest(
                    stop_price=rounded_stop,
                    limit_price=limit_price,
                ),
            )
            return _resolve_replaced_id(replaced)

        replace_request = ReplaceOrderRequest(stop_price=rounded_stop)
        try:
            replaced = trading_client.replace_order_by_id(
                order_id=cleaned_order_id,
                order_data=replace_request,
            )
        except Exception as exc:
            if "limit_price" not in str(exc).lower():
                raise
            limit_price = calculate_limit_sell_price(
                reference_price=rounded_stop,
                slippage_pct=self.config.exit_slippage_pct,
            )
            replaced = trading_client.replace_order_by_id(
                order_id=cleaned_order_id,
                order_data=ReplaceOrderRequest(
                    stop_price=rounded_stop,
                    limit_price=limit_price,
                ),
            )
        return _resolve_replaced_id(replaced)

    def get_account_snapshot(self) -> AccountSnapshot | None:
        """Fetch live or paper account balances and daily PnL from the broker."""
        if self._trading_client is None:
            return None

        account = self._trading_client.get_account()
        equity = _to_float(getattr(account, "equity", None), default=0.0)
        cash = _to_float(getattr(account, "cash", None), default=0.0)
        buying_power = _to_float(getattr(account, "buying_power", None), default=0.0)
        last_equity = _to_float(getattr(account, "last_equity", None), default=equity)
        daily_pnl = equity - last_equity

        return AccountSnapshot(
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            last_equity=last_equity,
            daily_pnl=daily_pnl,
        )

    def get_open_positions(
        self,
        sector_map: Mapping[str, str] | None = None,
        default_sector: str = "",
    ) -> list[PortfolioPosition]:
        """Fetch open broker positions normalized as PortfolioPosition objects."""
        if self._trading_client is None:
            return []

        raw_positions = self._trading_client.get_all_positions() or []
        normalized_sectors = {
            k.strip().upper(): v for k, v in (sector_map or {}).items()
        }
        positions: list[PortfolioPosition] = []
        for pos in raw_positions:
            symbol = str(getattr(pos, "symbol", "") or "").strip().upper()
            if not symbol:
                continue
            shares = _to_float(getattr(pos, "qty", None), default=0.0)
            market_value = _to_float(getattr(pos, "market_value", None), default=0.0)
            raw_avg = getattr(pos, "avg_entry_price", None)
            if raw_avg is None:
                raw_avg = getattr(pos, "avg_price", None)
            avg_price = _to_float(raw_avg, default=0.0)
            sector = normalized_sectors.get(
                symbol,
                str(getattr(pos, "sector", "") or default_sector),
            )
            raw_intraday_pl = getattr(pos, "unrealized_intraday_pl", None)
            intraday_pl = (
                _to_float(raw_intraday_pl, default=0.0)
                if raw_intraday_pl is not None
                else None
            )
            positions.append(
                PortfolioPosition(
                    symbol=symbol,
                    sector=sector,
                    market_value=market_value,
                    shares=shares,
                    avg_price=avg_price,
                    unrealized_intraday_pl=intraday_pl,
                )
            )
        return positions

    def reconcile_pending_orders(
        self,
        now: datetime | None = None,
    ) -> int:
        """Sync non-terminal SQLite BUY/SELL orders with closed broker order statuses and fill prices."""
        if self.audit_store is None or self._trading_client is None:
            return 0
        get_orders_fn = getattr(self._trading_client, "get_orders", None)
        if not callable(get_orders_fn):
            return 0

        pending_statuses = {
            "pending_new",
            "new",
            "accepted",
            "submitted",
            "partially_filled",
        }
        local_pending = [
            rec
            for rec in self.audit_store.get_orders(limit=60)
            if rec.status in pending_statuses
        ]
        if not local_pending:
            return 0

        try:
            closed_orders = (
                get_orders_fn(
                    filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=100)
                )
                or []
            )
        except Exception:
            return 0

        by_client_id: dict[str, Any] = {}
        by_broker_id: dict[str, Any] = {}
        for bo in closed_orders:
            cid = str(getattr(bo, "client_order_id", "") or "").strip()
            bid = str(getattr(bo, "id", "") or "").strip()
            if cid:
                by_client_id[cid] = bo
            if bid:
                by_broker_id[bid] = bo

        now_ny = ensure_ny_datetime(now)
        updated_count = 0
        terminal_statuses = _FILLED_ORDER_STATUSES | {
            "canceled",
            "cancelled",
            "expired",
            "rejected",
        }
        for rec in local_pending:
            matched = by_client_id.get(rec.client_order_id) or (
                by_broker_id.get(rec.broker_order_id) if rec.broker_order_id else None
            )
            if matched is None:
                continue
            status_val = _extract_broker_status(matched, default="")
            if status_val not in terminal_statuses:
                continue
            fill_p = (
                _to_float(getattr(matched, "filled_avg_price", None), default=0.0)
                if status_val in _FILLED_ORDER_STATUSES
                else 0.0
            )
            raw_bid = getattr(matched, "id", None)
            resolved_bid = str(raw_bid) if raw_bid is not None else rec.broker_order_id
            if self.audit_store.update_order_status(
                client_order_id=rec.client_order_id,
                status="filled" if status_val in _FILLED_ORDER_STATUSES else status_val,
                broker_order_id=resolved_bid,
                updated_at=now_ny,
                filled_price=fill_p if fill_p > 0.0 else None,
            ):
                updated_count += 1
        return updated_count

    def reconcile_managed_positions(
        self,
        atr_lookup: Mapping[str, float] | None = None,
        now: datetime | None = None,
        ensure_protective_stops: bool = False,
    ) -> list[ManagedPosition]:
        """Reconstruct crash-safe ManagedPositions from broker state and SQLite position_state."""
        now_ny = ensure_ny_datetime(now)
        self.last_broker_closed_positions = []
        if type(self._trading_client) is TradingClient:
            self.reconcile_pending_orders(now=now_ny)
        normalized_atr = {
            k.strip().upper(): float(v)
            for k, v in (atr_lookup or {}).items()
            if float(v) > 0.0
        }

        stored_by_symbol = (
            {rec.symbol: rec for rec in self.audit_store.get_open_position_states()}
            if self.audit_store is not None
            else {}
        )

        if self._trading_client is None:
            return [
                ManagedPosition(
                    symbol=rec.symbol,
                    qty=rec.qty,
                    entry_price=rec.entry_price,
                    current_stop_price=rec.current_stop_price,
                    atr_14=normalized_atr.get(rec.symbol, rec.atr_14),
                    opened_at=rec.opened_at,
                    highest_price=rec.highest_price,
                    stop_order_id=rec.stop_order_id,
                    client_order_id=rec.client_order_id,
                    partial_take_profit_done=rec.partial_take_profit_done,
                )
                for rec in stored_by_symbol.values()
            ]

        raw_positions = self._trading_client.get_all_positions() or []

        stop_orders_by_symbol: dict[str, tuple[str | None, float]] = {}
        bracket_protected_symbols: set[str] = set()
        recent_buy_filled_at: dict[str, datetime] = {}
        get_orders_fn = getattr(self._trading_client, "get_orders", None)
        if callable(get_orders_fn):
            open_orders = (
                get_orders_fn(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)) or []
            )
            for order in open_orders:
                sym = str(getattr(order, "symbol", "") or "").strip().upper()
                if not sym:
                    continue
                side_val = str(
                    getattr(getattr(order, "side", ""), "value", getattr(order, "side", ""))
                ).lower()
                type_val = str(
                    getattr(
                        getattr(order, "order_type", getattr(order, "type", "")),
                        "value",
                        getattr(order, "order_type", getattr(order, "type", "")),
                    )
                ).lower()
                class_val = str(
                    getattr(
                        getattr(order, "order_class", ""),
                        "value",
                        getattr(order, "order_class", ""),
                    )
                ).lower()
                if side_val == "sell" and class_val == "bracket":
                    bracket_protected_symbols.add(sym)
                raw_stop = getattr(order, "stop_price", None)
                if side_val == "sell" and "stop" in type_val and raw_stop is not None:
                    stop_price = _to_float(raw_stop, default=0.0)
                    raw_id = getattr(order, "id", None)
                    stop_id = str(raw_id) if raw_id is not None else None
                    prev = stop_orders_by_symbol.get(sym)
                    if prev is None or stop_price > prev[1]:
                        stop_orders_by_symbol[sym] = (stop_id, stop_price)

            # Bracket SELL STOP partner legs have status=HELD on Alpaca and are omitted from status=OPEN.
            recent_buy_filled_at: dict[str, datetime] = {}
            missing_bracket_stops = bracket_protected_symbols - set(stop_orders_by_symbol.keys())
            need_cold_fill_lookup = any(
                str(getattr(p, "symbol", "") or "").strip().upper() not in stored_by_symbol
                for p in raw_positions
            )
            if (missing_bracket_stops or need_cold_fill_lookup) and type(
                self._trading_client
            ) is TradingClient:
                recent_orders = (
                    get_orders_fn(
                        filter=GetOrdersRequest(status=QueryOrderStatus.ALL, limit=100)
                    )
                    or []
                )
                for order in recent_orders:
                    sym = str(getattr(order, "symbol", "") or "").strip().upper()
                    if not sym:
                        continue
                    status_val = _extract_broker_status(order, default="")
                    side_val = str(
                        getattr(getattr(order, "side", ""), "value", getattr(order, "side", ""))
                    ).lower()
                    if (
                        side_val == "buy"
                        and status_val in _FILLED_ORDER_STATUSES
                        and sym not in recent_buy_filled_at
                    ):
                        raw_ts = getattr(order, "filled_at", None) or getattr(
                            order, "submitted_at", None
                        )
                        if isinstance(raw_ts, datetime):
                            recent_buy_filled_at[sym] = ensure_ny_datetime(raw_ts)
                    if sym not in missing_bracket_stops:
                        continue
                    if status_val not in {"held", "new", "accepted", "pending_new"}:
                        continue
                    type_val = str(
                        getattr(
                            getattr(order, "type", getattr(order, "order_type", "")),
                            "value",
                            getattr(order, "type", getattr(order, "order_type", "")),
                        )
                    ).lower()
                    raw_stop = getattr(order, "stop_price", None)
                    if side_val == "sell" and "stop" in type_val and raw_stop is not None:
                        stop_price = _to_float(raw_stop, default=0.0)
                        raw_id = getattr(order, "id", None)
                        stop_id = str(raw_id) if raw_id is not None else None
                        prev = stop_orders_by_symbol.get(sym)
                        if prev is None or stop_price > prev[1]:
                            stop_orders_by_symbol[sym] = (stop_id, stop_price)

        reconciled: list[ManagedPosition] = []
        active_symbols: set[str] = set()

        for pos in raw_positions:
            symbol = str(getattr(pos, "symbol", "") or "").strip().upper()
            if not symbol:
                continue
            qty = _to_float(getattr(pos, "qty", None), default=0.0)
            raw_avg = getattr(pos, "avg_entry_price", None)
            if raw_avg is None:
                raw_avg = getattr(pos, "avg_price", None)
            entry_price = _to_float(raw_avg, default=0.0)
            if qty <= 0.0 or entry_price <= 0.0:
                continue

            active_symbols.add(symbol)
            stored = stored_by_symbol.get(symbol)
            broker_stop_id, broker_stop_price = stop_orders_by_symbol.get(symbol, (None, 0.0))

            recent_buy_order = None
            if self.audit_store is not None:
                for rec in self.audit_store.get_orders(symbol=symbol, limit=5):
                    if rec.side == "BUY" and rec.status != "dry_run":
                        recent_buy_order = rec
                        if rec.status not in _FILLED_ORDER_STATUSES:
                            self.audit_store.update_order_status(
                                client_order_id=rec.client_order_id,
                                status="filled",
                                updated_at=now_ny,
                            )
                        break

            order_stop_price = (
                float(recent_buy_order.stop_price)
                if recent_buy_order is not None and recent_buy_order.stop_price is not None
                else 0.0
            )
            order_atr = (
                float(recent_buy_order.metadata["atr_14"])
                if recent_buy_order is not None
                and isinstance(recent_buy_order.metadata.get("atr_14"), (int, float))
                and float(recent_buy_order.metadata["atr_14"]) > 0.0
                else 0.0
            )

            stored_stop = stored.current_stop_price if stored is not None else 0.0
            current_stop = max(broker_stop_price, stored_stop, order_stop_price)
            atr_14 = normalized_atr.get(
                symbol,
                stored.atr_14
                if stored is not None and stored.atr_14 > 0.0
                else (order_atr if order_atr > 0.0 else round(entry_price * 0.02, 4)),
            )
            if current_stop <= 0.0:
                current_stop = round(
                    max(0.0, entry_price - atr_14 * self.config.trailing_atr_multiplier),
                    2,
                )

            # When recovering an unknown pre-existing holding cold (no local DB history and no
            # broker fill timestamp), backdate opened_at past the 5-minute flash-crash window so
            # an existing swing drawdown never triggers a false flash-crash emergency sell.
            cold_fallback_opened = now_ny - timedelta(
                minutes=max(15.0, self.config.flash_crash_window_minutes + 10.0)
            )
            opened_at = (
                stored.opened_at
                if stored is not None
                else (
                    recent_buy_order.created_at
                    if recent_buy_order is not None
                    else recent_buy_filled_at.get(symbol, cold_fallback_opened)
                )
            )
            highest_price = (
                max(entry_price, stored.highest_price)
                if stored is not None
                else entry_price
            )
            stop_order_id = broker_stop_id or (stored.stop_order_id if stored is not None else None)
            is_fractional_pos = abs(float(qty) - round(float(qty))) > 1e-6
            if (
                ensure_protective_stops
                and not is_fractional_pos
                and broker_stop_id is None
                and symbol not in bracket_protected_symbols
                and current_stop > 0.0
            ):
                current_mkt_price = _to_float(getattr(pos, "current_price", None), default=0.0)
                if current_mkt_price <= 0.0 and qty > 0.0:
                    mkt_val = _to_float(getattr(pos, "market_value", None), default=0.0)
                    current_mkt_price = mkt_val / qty if mkt_val > 0.0 else entry_price
                safe_stop = round(min(current_stop, current_mkt_price * 0.995), 2) if current_mkt_price > 0.0 else round(current_stop, 2)
                if safe_stop > 0.0:
                    try:
                        stop_res = self.submit_protective_stop_limit(
                            symbol=symbol,
                            qty=qty,
                            stop_price=safe_stop,
                            dry_run=False,
                        )
                        if stop_res.broker_order_id:
                            stop_order_id = stop_res.broker_order_id
                        current_stop = safe_stop
                    except Exception:
                        pass
            client_order_id = (
                stored.client_order_id
                if stored is not None
                else (recent_buy_order.client_order_id if recent_buy_order is not None else None)
            )

            partial_done = stored.partial_take_profit_done if stored is not None else False
            if self.audit_store is not None:
                self.audit_store.upsert_position_state(
                    symbol=symbol,
                    qty=qty,
                    entry_price=entry_price,
                    current_stop_price=current_stop,
                    atr_14=atr_14,
                    opened_at=opened_at,
                    highest_price=highest_price,
                    stop_order_id=stop_order_id,
                    client_order_id=client_order_id,
                    updated_at=now_ny,
                    partial_take_profit_done=partial_done,
                )

            reconciled.append(
                ManagedPosition(
                    symbol=symbol,
                    qty=qty,
                    entry_price=entry_price,
                    current_stop_price=current_stop,
                    atr_14=atr_14,
                    opened_at=opened_at,
                    highest_price=highest_price,
                    stop_order_id=stop_order_id,
                    client_order_id=client_order_id,
                    partial_take_profit_done=partial_done,
                )
            )

        if self.audit_store is not None:
            stale_symbols = sorted(set(stored_by_symbol.keys()) - active_symbols)
            broker_sell_fills: dict[str, tuple[float, str]] = {}
            if stale_symbols and callable(get_orders_fn):
                try:
                    closed_orders = (
                        get_orders_fn(
                            filter=GetOrdersRequest(status=QueryOrderStatus.ALL, limit=100)
                        )
                        or []
                    )
                    for order in closed_orders:
                        sym = str(getattr(order, "symbol", "") or "").strip().upper()
                        if sym not in stale_symbols or sym in broker_sell_fills:
                            continue
                        status_val = _extract_broker_status(order, default="")
                        side_val = str(
                            getattr(
                                getattr(order, "side", ""),
                                "value",
                                getattr(order, "side", ""),
                            )
                        ).lower()
                        if side_val == "sell" and status_val in _FILLED_ORDER_STATUSES:
                            fill_p = _to_float(
                                getattr(order, "filled_avg_price", None),
                                default=_to_float(
                                    getattr(order, "limit_price", None),
                                    default=_to_float(getattr(order, "stop_price", None), default=0.0),
                                ),
                            )
                            type_val = str(
                                getattr(
                                    getattr(order, "type", getattr(order, "order_type", "")),
                                    "value",
                                    getattr(order, "type", getattr(order, "order_type", "")),
                                )
                            ).lower()
                            broker_sell_fills[sym] = (fill_p, type_val)
                except Exception:
                    pass

            for stale_symbol in stale_symbols:
                stored_rec = stored_by_symbol[stale_symbol]
                fill_price, order_type_val = broker_sell_fills.get(
                    stale_symbol, (stored_rec.current_stop_price, "stop_limit")
                )
                exit_price = fill_price if fill_price > 0.0 else stored_rec.current_stop_price
                is_profit = exit_price > stored_rec.entry_price
                close_action = (
                    "TAKE_PROFIT_EXIT"
                    if is_profit and "stop" not in order_type_val
                    else "TRAILING_STOP_EXIT"
                )
                close_reason = (
                    f"Broker GTC {order_type_val or 'protective'} order filled between cycles at ${exit_price:,.2f}"
                )
                self.last_broker_closed_positions.append(
                    {
                        "symbol": stale_symbol,
                        "qty": stored_rec.qty,
                        "entry_price": stored_rec.entry_price,
                        "exit_price": exit_price,
                        "action": close_action,
                        "reason": close_reason,
                    }
                )
                self.audit_store.delete_position_state(stale_symbol)

        return reconciled

    def get_open_buy_orders(self) -> tuple[set[str], float]:
        """Return (symbols_with_open_buy_orders, total_reserved_buy_notional) from the broker."""
        get_orders_fn = getattr(self.trading_client, "get_orders", None)
        if not callable(get_orders_fn):
            return set(), 0.0
        try:
            open_orders = (
                get_orders_fn(
                    filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=100)
                )
                or []
            )
        except Exception:
            return set(), 0.0

        open_buy_symbols: set[str] = set()
        reserved_notional = 0.0
        for order in open_orders:
            side_raw = getattr(order, "side", "")
            side_val = str(getattr(side_raw, "value", side_raw)).strip().lower()
            if side_val != "buy":
                continue
            sym = str(getattr(order, "symbol", "") or "").strip().upper()
            if not sym:
                continue
            open_buy_symbols.add(sym)
            qty = _to_float(getattr(order, "qty", None), default=0.0)
            filled_qty = _to_float(getattr(order, "filled_qty", None), default=0.0)
            remaining_qty = max(0.0, qty - filled_qty)
            limit_price = _to_float(getattr(order, "limit_price", None), default=0.0)
            if remaining_qty > 0.0 and limit_price > 0.0:
                reserved_notional += remaining_qty * limit_price
            else:
                reserved_notional += max(
                    0.0, _to_float(getattr(order, "notional", None), default=0.0)
                )
        return open_buy_symbols, round(reserved_notional, 2)
