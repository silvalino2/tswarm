"""Brokerage adapter interface, Live CCXT Exchange Adapter, and Paper Sandbox."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any
from uuid import uuid4

from trading_system.config import Settings
from trading_system.models import (
    Order,
    OrderStatus,
    OrderType,
    Position,
    Side,
    TradeRecord,
    WithdrawalRecord,
    utcnow,
)
from trading_system.risk_engine import AsymmetricRiskEngine

logger = logging.getLogger(__name__)


class BrokerAdapter(ABC):
    """Abstract exchange/brokerage interface."""

    @abstractmethod
    def place_order(
        self,
        symbol: str,
        side: Side,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        strategy_id: str = "",
    ) -> Order:
        """Submit an order to the brokerage."""

    @abstractmethod
    def cancel_order(self, order_id: str, symbol: str | None = None) -> bool:
        """Cancel an open order by ID."""

    @abstractmethod
    def cancel_all_orders(self) -> int:
        """Cancel all open orders and return the count cancelled."""

    @abstractmethod
    def get_balance(self) -> float:
        """Return available free quote-currency balance in USD/USDT."""

    @abstractmethod
    def get_positions(self) -> dict[str, Position]:
        """Return active open positions keyed by symbol."""

    @abstractmethod
    def get_equity(self) -> float:
        """Return total account equity (cash + unrealized/spot holdings)."""

    @abstractmethod
    def update_market_price(self, symbol: str, price: float) -> list[TradeRecord]:
        """Update mark price, evaluate trailing stops/open orders, and return closed trades."""

    @abstractmethod
    def liquidate_all(self, reason: str = "KILL_SWITCH") -> list[TradeRecord]:
        """Cancel all open orders and close all positions at market."""

    @abstractmethod
    def withdraw_to_wallet(
        self,
        amount: float,
        address: str,
        asset: str = "USDT",
        network: str = "",
        tag: str = "",
    ) -> WithdrawalRecord:
        """Withdraw funds from the exchange account to an external wallet address."""


class LiveCCXTBrokerAdapter(BrokerAdapter):
    """Real live exchange adapter powered by CCXT.

    Connects directly to the user's exchange account (Binance, Bybit, OKX, Kraken, etc.),
    executes real orders, tracks real balances/positions, and executes real wallet withdrawals.
    """

    def __init__(
        self,
        settings: Settings,
        risk_engine: AsymmetricRiskEngine,
        exchange_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.risk_engine = risk_engine
        self.positions: dict[str, Position] = {}
        self.orders: dict[str, Order] = {}
        self.market_prices: dict[str, float] = {}

        if exchange_client is not None:
            self.exchange = exchange_client
        else:
            if not settings.exchange_api_key or not settings.exchange_api_secret:
                raise ValueError(
                    "LIVE mode requires EXCHANGE_API_KEY and EXCHANGE_API_SECRET."
                )
            try:
                import ccxt  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "ccxt package is required for live exchange trading. Install with `pip install ccxt`."
                ) from exc

            exchange_cls = getattr(ccxt, settings.exchange_name.lower(), None)
            if exchange_cls is None:
                raise ValueError(f"Unsupported exchange '{settings.exchange_name}' in CCXT.")

            cfg: dict[str, Any] = {
                "apiKey": settings.exchange_api_key,
                "secret": settings.exchange_api_secret,
                "enableRateLimit": True,
                "options": {"defaultType": "spot"},
            }
            if settings.exchange_passphrase:
                cfg["password"] = settings.exchange_passphrase

            self.exchange = exchange_cls(cfg)
            if settings.exchange_sandbox and hasattr(self.exchange, "set_sandbox_mode"):
                self.exchange.set_sandbox_mode(True)

        self.verify_connection()

    def verify_connection(self) -> None:
        """Fail fast on startup if exchange credentials or markets cannot be loaded."""
        self.exchange.load_markets()
        self.exchange.fetch_balance()
        logger.info(
            "Connected to live exchange '%s' (sandbox=%s)",
            self.settings.exchange_name,
            self.settings.exchange_sandbox,
        )

    def fetch_ohlcv(self, symbol: str, timeframe: str | None = None, limit: int | None = None) -> list[float]:
        """Fetch real historical close prices from the exchange."""
        tf = timeframe or self.settings.timeframe
        lim = limit or self.settings.ohlcv_limit
        candles = self.exchange.fetch_ohlcv(symbol, timeframe=tf, limit=lim)
        closes = [float(c[4]) for c in candles if len(c) >= 5]
        if closes:
            self.market_prices[symbol] = closes[-1]
        return closes

    def get_balance(self) -> float:
        bal = self.exchange.fetch_balance()
        quote = self.settings.quote_asset.upper()
        free_map = bal.get("free", {}) or {}
        if quote in free_map and free_map[quote] is not None:
            return float(free_map[quote])
        quote_entry = bal.get(quote, {}) or {}
        return float(quote_entry.get("free", 0.0) or 0.0)

    def get_positions(self) -> dict[str, Position]:
        return dict(self.positions)

    def get_equity(self) -> float:
        bal = self.exchange.fetch_balance()
        quote = self.settings.quote_asset.upper()
        total_map = bal.get("total", {}) or {}
        equity = float(total_map.get(quote, 0.0) or 0.0)

        for sym, pos in self.positions.items():
            base = sym.split("/")[0].upper()
            base_qty = float(total_map.get(base, pos.quantity) or 0.0)
            if base_qty <= 0.0:
                continue
            price = self.market_prices.get(sym)
            if price is None:
                ticker = self.exchange.fetch_ticker(sym)
                price = float(ticker.get("last") or ticker.get("close") or pos.current_price)
                self.market_prices[sym] = price
            equity += base_qty * price
        return round(max(0.0, equity), 8)

    def _precision_amount(self, symbol: str, quantity: float) -> float:
        if hasattr(self.exchange, "amount_to_precision"):
            return float(self.exchange.amount_to_precision(symbol, quantity))
        return quantity

    def _precision_price(self, symbol: str, price: float) -> float:
        if hasattr(self.exchange, "price_to_precision"):
            return float(self.exchange.price_to_precision(symbol, price))
        return price

    def place_order(
        self,
        symbol: str,
        side: Side,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        strategy_id: str = "",
    ) -> Order:
        qty = self._precision_amount(symbol, quantity)
        if qty <= 0.0:
            return Order(
                order_id=f"rej-{uuid4().hex[:10]}",
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=quantity,
                status=OrderStatus.REJECTED,
                strategy_id=strategy_id,
            )

        ccxt_side = side.value.lower()
        ccxt_type = order_type.value.lower()
        px = self._precision_price(symbol, price) if price is not None else None

        raw = self.exchange.create_order(
            symbol=symbol,
            type=ccxt_type,
            side=ccxt_side,
            amount=qty,
            price=px if order_type == OrderType.LIMIT else None,
        )
        order_id = str(raw.get("id") or f"ord-{uuid4().hex[:12]}")
        avg_price = float(raw.get("average") or raw.get("price") or price or 0.0)
        fee_info = raw.get("fee") or {}
        fee_cost = float(fee_info.get("cost") or 0.0)
        raw_status = str(raw.get("status") or "").lower()
        mapped_status = (
            OrderStatus.FILLED
            if raw_status in ("closed", "filled") or order_type == OrderType.MARKET
            else OrderStatus.OPEN
        )

        order = Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=qty,
            price=px,
            status=mapped_status,
            filled_price=avg_price if avg_price > 0 else None,
            fee_usd=fee_cost,
            strategy_id=strategy_id,
        )
        self.orders[order_id] = order

        if mapped_status == OrderStatus.FILLED and avg_price > 0:
            existing = self.positions.get(symbol)
            if existing is not None and existing.side != side:
                self.positions.pop(symbol, None)
            elif existing is None:
                self.positions[symbol] = Position(
                    symbol=symbol,
                    side=side,
                    quantity=qty,
                    entry_price=avg_price,
                    current_price=avg_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    highest_price=avg_price,
                    lowest_price=avg_price,
                    strategy_id=strategy_id,
                )
        return order

    def cancel_order(self, order_id: str, symbol: str | None = None) -> bool:
        ord_obj = self.orders.get(order_id)
        sym = symbol or (ord_obj.symbol if ord_obj else None)
        self.exchange.cancel_order(order_id, sym)
        if ord_obj is not None:
            ord_obj.status = OrderStatus.CANCELLED
            ord_obj.updated_at = utcnow()
        return True

    def cancel_all_orders(self) -> int:
        cancelled = 0
        for sym in self.settings.pairs_list:
            try:
                open_orders = self.exchange.fetch_open_orders(sym)
                for raw in open_orders:
                    oid = str(raw["id"])
                    self.exchange.cancel_order(oid, sym)
                    if oid in self.orders:
                        self.orders[oid].status = OrderStatus.CANCELLED
                    cancelled += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed cancelling open orders for %s: %s", sym, exc)
        return cancelled

    def update_market_price(self, symbol: str, price: float) -> list[TradeRecord]:
        self.market_prices[symbol] = price
        closed_trades: list[TradeRecord] = []
        pos = self.positions.get(symbol)
        if pos is None:
            return closed_trades

        self.risk_engine.update_trailing_stop(pos, price)
        exit_reason: str | None = None
        if self.risk_engine.should_trigger_stop(pos, price):
            exit_reason = "TRAILING_STOP" if pos.breakeven_armed else "STOP_LOSS"
        elif pos.take_profit is not None:
            if (pos.side == Side.BUY and price >= pos.take_profit) or (
                pos.side == Side.SELL and price <= pos.take_profit
            ):
                exit_reason = "TAKE_PROFIT"

        if exit_reason is not None:
            close_side = Side.SELL if pos.side == Side.BUY else Side.BUY
            ord_res = self.place_order(
                symbol=symbol,
                side=close_side,
                quantity=pos.quantity,
                order_type=OrderType.MARKET,
                price=price,
                strategy_id=pos.strategy_id,
            )
            exit_px = ord_res.filled_price or price
            gross = (
                (exit_px - pos.entry_price) * pos.quantity
                if pos.side == Side.BUY
                else (pos.entry_price - exit_px) * pos.quantity
            )
            closed_trades.append(
                TradeRecord(
                    trade_id=f"trd-{uuid4().hex[:12]}",
                    symbol=symbol,
                    side=pos.side,
                    quantity=pos.quantity,
                    entry_price=pos.entry_price,
                    exit_price=exit_px,
                    realized_pnl=round(gross - ord_res.fee_usd, 8),
                    fee_usd=ord_res.fee_usd,
                    strategy_id=pos.strategy_id,
                    exit_reason=exit_reason,
                )
            )
        return closed_trades

    def liquidate_all(self, reason: str = "KILL_SWITCH") -> list[TradeRecord]:
        self.cancel_all_orders()
        closed: list[TradeRecord] = []
        for sym, pos in list(self.positions.items()):
            close_side = Side.SELL if pos.side == Side.BUY else Side.BUY
            mark = self.market_prices.get(sym, pos.current_price)
            ord_res = self.place_order(
                symbol=sym,
                side=close_side,
                quantity=pos.quantity,
                order_type=OrderType.MARKET,
                price=mark,
                strategy_id=pos.strategy_id,
            )
            exit_px = ord_res.filled_price or mark
            gross = (
                (exit_px - pos.entry_price) * pos.quantity
                if pos.side == Side.BUY
                else (pos.entry_price - exit_px) * pos.quantity
            )
            closed.append(
                TradeRecord(
                    trade_id=f"trd-{uuid4().hex[:12]}",
                    symbol=sym,
                    side=pos.side,
                    quantity=pos.quantity,
                    entry_price=pos.entry_price,
                    exit_price=exit_px,
                    realized_pnl=round(gross - ord_res.fee_usd, 8),
                    fee_usd=ord_res.fee_usd,
                    strategy_id=pos.strategy_id,
                    exit_reason=reason,
                )
            )
        return closed

    def withdraw_to_wallet(
        self,
        amount: float,
        address: str,
        asset: str = "USDT",
        network: str = "",
        tag: str = "",
    ) -> WithdrawalRecord:
        if not address:
            raise ValueError("WITHDRAWAL_WALLET_ADDRESS must be set to withdraw funds.")
        if amount <= 0.0:
            raise ValueError("Withdrawal amount must be positive.")

        params: dict[str, Any] = {}
        if network:
            params["network"] = network

        res = self.exchange.withdraw(
            code=asset.upper(),
            amount=amount,
            address=address,
            tag=tag or None,
            params=params,
        )
        return WithdrawalRecord(
            withdrawal_id=str(res.get("id") or f"wd-{uuid4().hex[:12]}"),
            asset=asset.upper(),
            amount=float(res.get("amount") or amount),
            address=address,
            network=network,
            status=str(res.get("status") or "SUBMITTED"),
            tx_id=str(res.get("txid") or ""),
        )


class PaperBrokerAdapter(BrokerAdapter):
    """In-memory deterministic broker used strictly for offline unit tests."""

    def __init__(
        self,
        settings: Settings,
        risk_engine: AsymmetricRiskEngine,
        initial_cash_usd: float | None = None,
    ) -> None:
        self.settings = settings
        self.risk_engine = risk_engine
        self.cash_usd: float = (
            initial_cash_usd if initial_cash_usd is not None else settings.initial_capital_usd
        )
        self.realized_pnl_usd: float = 0.0
        self.market_prices: dict[str, float] = {}
        self.orders: dict[str, Order] = {}
        self.positions: dict[str, Position] = {}
        self.trade_history: list[TradeRecord] = []
        self.withdrawals: list[WithdrawalRecord] = []

    def _apply_slippage(self, price: float, side: Side) -> float:
        slip = self.settings.paper_slippage_bps / 10_000.0
        return price * (1.0 + slip) if side == Side.BUY else price * (1.0 - slip)

    def _compute_fee(self, notional: float) -> float:
        return notional * (self.settings.paper_fee_bps / 10_000.0)

    def set_price(self, symbol: str, price: float) -> None:
        if price <= 0.0:
            raise ValueError("price must be positive")
        self.market_prices[symbol] = price

    def get_balance(self) -> float:
        return round(self.cash_usd, 8)

    def get_positions(self) -> dict[str, Position]:
        return dict(self.positions)

    def get_equity(self) -> float:
        equity = self.cash_usd
        for sym, pos in self.positions.items():
            mark = self.market_prices.get(sym, pos.current_price)
            if pos.side == Side.BUY:
                equity += mark * pos.quantity
            else:
                equity += pos.entry_price * pos.quantity + pos.unrealized_pnl(mark)
        return round(max(0.0, equity), 8)

    def place_order(
        self,
        symbol: str,
        side: Side,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        strategy_id: str = "",
    ) -> Order:
        order_id = f"ord-{uuid4().hex[:12]}"
        order = Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            strategy_id=strategy_id,
        )

        if order_type != OrderType.MARKET:
            self.orders[order_id] = order
            return order

        ref_price = price or self.market_prices.get(symbol)
        if ref_price is None or ref_price <= 0.0:
            order.status = OrderStatus.REJECTED
            self.orders[order_id] = order
            return order

        fill_price = self._apply_slippage(ref_price, side)
        notional = fill_price * quantity
        fee = self._compute_fee(notional)

        existing = self.positions.get(symbol)
        if existing is not None and existing.side != side:
            close_qty = min(existing.quantity, quantity)
            trade = self._close_position_partial(
                existing, close_qty, fill_price, fee, exit_reason="SIGNAL_EXIT"
            )
            self.trade_history.append(trade)
            order.status = OrderStatus.FILLED
            order.filled_price = fill_price
            order.fee_usd = fee
            order.updated_at = utcnow()
            self.orders[order_id] = order
            return order

        total_cost = notional + fee
        if total_cost > self.cash_usd + 1e-9:
            order.status = OrderStatus.REJECTED
            self.orders[order_id] = order
            return order

        self.cash_usd -= total_cost
        if existing is None:
            self.positions[symbol] = Position(
                symbol=symbol,
                side=side,
                quantity=quantity,
                entry_price=fill_price,
                current_price=ref_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                highest_price=fill_price,
                lowest_price=fill_price,
                strategy_id=strategy_id,
            )
        else:
            new_qty = existing.quantity + quantity
            existing.entry_price = (
                (existing.entry_price * existing.quantity) + (fill_price * quantity)
            ) / new_qty
            existing.quantity = new_qty
            existing.current_price = ref_price
            if stop_loss is not None:
                existing.stop_loss = stop_loss

        order.status = OrderStatus.FILLED
        order.filled_price = fill_price
        order.fee_usd = fee
        order.updated_at = utcnow()
        self.orders[order_id] = order
        return order

    def _close_position_partial(
        self,
        pos: Position,
        close_qty: float,
        exit_price: float,
        fee: float,
        exit_reason: str,
    ) -> TradeRecord:
        if pos.side == Side.BUY:
            gross_pnl = (exit_price - pos.entry_price) * close_qty
            proceeds = exit_price * close_qty
        else:
            gross_pnl = (pos.entry_price - exit_price) * close_qty
            proceeds = (pos.entry_price * close_qty) + gross_pnl

        net_pnl = gross_pnl - fee
        self.cash_usd += proceeds - fee
        self.realized_pnl_usd += net_pnl

        if close_qty >= pos.quantity - 1e-10:
            self.positions.pop(pos.symbol, None)
        else:
            pos.quantity -= close_qty

        return TradeRecord(
            trade_id=f"trd-{uuid4().hex[:12]}",
            symbol=pos.symbol,
            side=pos.side,
            quantity=close_qty,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            realized_pnl=round(net_pnl, 8),
            fee_usd=round(fee, 8),
            strategy_id=pos.strategy_id,
            exit_reason=exit_reason,
        )

    def cancel_order(self, order_id: str, symbol: str | None = None) -> bool:
        order = self.orders.get(order_id)
        if order is None or order.status != OrderStatus.OPEN:
            return False
        order.status = OrderStatus.CANCELLED
        order.updated_at = utcnow()
        return True

    def cancel_all_orders(self) -> int:
        count = 0
        for order in self.orders.values():
            if order.status == OrderStatus.OPEN:
                order.status = OrderStatus.CANCELLED
                order.updated_at = utcnow()
                count += 1
        return count

    def update_market_price(self, symbol: str, price: float) -> list[TradeRecord]:
        self.set_price(symbol, price)
        closed_trades: list[TradeRecord] = []

        for order in list(self.orders.values()):
            if order.symbol != symbol or order.status != OrderStatus.OPEN:
                continue
            if order.order_type == OrderType.LIMIT and order.price is not None:
                triggered = (
                    (order.side == Side.BUY and price <= order.price)
                    or (order.side == Side.SELL and price >= order.price)
                )
                if triggered:
                    order.status = OrderStatus.CANCELLED
                    self.place_order(
                        symbol=order.symbol,
                        side=order.side,
                        quantity=order.quantity,
                        order_type=OrderType.MARKET,
                        price=price,
                        strategy_id=order.strategy_id,
                    )

        pos = self.positions.get(symbol)
        if pos is not None:
            self.risk_engine.update_trailing_stop(pos, price)
            exit_reason: str | None = None
            if self.risk_engine.should_trigger_stop(pos, price):
                exit_reason = "TRAILING_STOP" if pos.breakeven_armed else "STOP_LOSS"
            elif pos.take_profit is not None:
                if (pos.side == Side.BUY and price >= pos.take_profit) or (
                    pos.side == Side.SELL and price <= pos.take_profit
                ):
                    exit_reason = "TAKE_PROFIT"

            if exit_reason is not None:
                close_side = Side.SELL if pos.side == Side.BUY else Side.BUY
                fill_price = self._apply_slippage(price, close_side)
                fee = self._compute_fee(fill_price * pos.quantity)
                trade = self._close_position_partial(
                    pos, pos.quantity, fill_price, fee, exit_reason=exit_reason
                )
                self.trade_history.append(trade)
                closed_trades.append(trade)

        return closed_trades

    def liquidate_all(self, reason: str = "KILL_SWITCH") -> list[TradeRecord]:
        self.cancel_all_orders()
        closed: list[TradeRecord] = []
        for sym, pos in list(self.positions.items()):
            mark = self.market_prices.get(sym, pos.current_price)
            close_side = Side.SELL if pos.side == Side.BUY else Side.BUY
            fill_price = self._apply_slippage(mark, close_side)
            fee = self._compute_fee(fill_price * pos.quantity)
            trade = self._close_position_partial(
                pos, pos.quantity, fill_price, fee, exit_reason=reason
            )
            self.trade_history.append(trade)
            closed.append(trade)
        return closed

    def withdraw_to_wallet(
        self,
        amount: float,
        address: str,
        asset: str = "USDT",
        network: str = "",
        tag: str = "",
    ) -> WithdrawalRecord:
        if not address or amount <= 0.0 or amount > self.cash_usd + 1e-9:
            return WithdrawalRecord(
                withdrawal_id=f"wd-rej-{uuid4().hex[:8]}",
                asset=asset,
                amount=amount,
                address=address,
                network=network,
                status="REJECTED",
                error="Invalid address or insufficient balance",
            )
        self.cash_usd -= amount
        rec = WithdrawalRecord(
            withdrawal_id=f"wd-{uuid4().hex[:12]}",
            asset=asset,
            amount=amount,
            address=address,
            network=network,
            status="SUBMITTED",
            tx_id=f"tx-{uuid4().hex[:16]}",
        )
        self.withdrawals.append(rec)
        return rec


class HeadwayMT5BrokerAdapter(BrokerAdapter):
    """Real live broker adapter for Headway via the official MetaTrader5 Python API.

    Requires the MetaTrader 5 terminal (logged into Headway or configured via
    MT5_LOGIN / MT5_PASSWORD / MT5_SERVER) with 'Allow algorithmic trading' enabled.
    """

    def __init__(
        self,
        settings: Settings,
        risk_engine: AsymmetricRiskEngine,
        mt5_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.risk_engine = risk_engine
        self.market_prices: dict[str, float] = {}
        self.orders: dict[str, Order] = {}
        self._trailing_state: dict[str, Position] = {}

        if mt5_client is not None:
            self.mt5 = mt5_client
        else:
            try:
                import MetaTrader5 as mt5  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "MetaTrader5 package is required for Headway MT5 trading. "
                    "Install on Windows with `pip install MetaTrader5`."
                ) from exc
            self.mt5 = mt5

        self.verify_connection()

    def verify_connection(self) -> None:
        """Initialize MT5 terminal IPC and authenticate to Headway account."""
        init_ok = (
            self.mt5.initialize(path=self.settings.mt5_path)
            if self.settings.mt5_path
            else self.mt5.initialize()
        )
        if not init_ok:
            raise RuntimeError(
                f"MT5 initialize() failed: {self.mt5.last_error()}. "
                "Ensure MetaTrader 5 terminal is installed and open."
            )

        if self.settings.mt5_login and self.settings.mt5_password:
            login_ok = self.mt5.login(
                login=self.settings.mt5_login,
                password=self.settings.mt5_password,
                server=self.settings.mt5_server,
            )
            if not login_ok:
                raise RuntimeError(
                    f"MT5 login() to '{self.settings.mt5_server}' failed: {self.mt5.last_error()}"
                )

        info = self.mt5.account_info()
        if info is None:
            raise RuntimeError(f"MT5 account_info() returned None: {self.mt5.last_error()}")
        logger.info(
            "Connected to Headway MT5 | login=%s server=%s balance=%.2f equity=%.2f",
            getattr(info, "login", "unknown"),
            getattr(info, "server", self.settings.mt5_server),
            float(getattr(info, "balance", 0.0)),
            float(getattr(info, "equity", 0.0)),
        )

    def _resolve_timeframe(self, timeframe: str) -> int:
        tf_map = {
            "1m": getattr(self.mt5, "TIMEFRAME_M1", 1),
            "5m": getattr(self.mt5, "TIMEFRAME_M5", 5),
            "15m": getattr(self.mt5, "TIMEFRAME_M15", 15),
            "30m": getattr(self.mt5, "TIMEFRAME_M30", 30),
            "1h": getattr(self.mt5, "TIMEFRAME_H1", 16385),
            "4h": getattr(self.mt5, "TIMEFRAME_H4", 16388),
            "1d": getattr(self.mt5, "TIMEFRAME_D1", 16408),
        }
        return tf_map.get(timeframe.lower(), getattr(self.mt5, "TIMEFRAME_M5", 5))

    def fetch_ohlcv(
        self, symbol: str, timeframe: str | None = None, limit: int | None = None
    ) -> list[float]:
        """Fetch real historical close prices from Headway MT5."""
        self.mt5.symbol_select(symbol, True)
        tf = self._resolve_timeframe(timeframe or self.settings.timeframe)
        lim = limit or self.settings.ohlcv_limit
        rates = self.mt5.copy_rates_from_pos(symbol, tf, 0, lim)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"MT5 copy_rates_from_pos failed for {symbol}: {self.mt5.last_error()}")
        closes: list[float] = []
        for bar in rates:
            close_px = float(bar["close"]) if isinstance(bar, dict) or hasattr(bar, "dtype") else float(bar[4])
            closes.append(close_px)
        if closes:
            self.market_prices[symbol] = closes[-1]
        return closes

    def get_balance(self) -> float:
        info = self.mt5.account_info()
        if info is None:
            raise RuntimeError(f"MT5 account_info() failed: {self.mt5.last_error()}")
        return float(info.balance)

    def get_equity(self) -> float:
        info = self.mt5.account_info()
        if info is None:
            raise RuntimeError(f"MT5 account_info() failed: {self.mt5.last_error()}")
        return float(info.equity)

    def get_positions(self) -> dict[str, Position]:
        raw_positions = self.mt5.positions_get() or []
        result: dict[str, Position] = {}
        buy_type = getattr(self.mt5, "POSITION_TYPE_BUY", 0)
        for p in raw_positions:
            sym = str(p.symbol)
            side = Side.BUY if p.type == buy_type else Side.SELL
            entry = float(p.price_open)
            curr = float(p.price_current)
            sl = float(p.sl) if getattr(p, "sl", 0.0) else None
            tp = float(p.tp) if getattr(p, "tp", 0.0) else None
            cached = self._trailing_state.get(sym)
            pos = Position(
                symbol=sym,
                side=side,
                quantity=float(p.volume),
                entry_price=entry,
                current_price=curr,
                stop_loss=sl,
                take_profit=tp,
                highest_price=max(cached.highest_price, curr) if cached else max(entry, curr),
                lowest_price=min(cached.lowest_price, curr) if cached else min(entry, curr),
                breakeven_armed=cached.breakeven_armed if cached else False,
                strategy_id=str(getattr(p, "comment", "")),
            )
            self._trailing_state[sym] = pos
            result[sym] = pos
        return result

    def _normalize_volume(self, symbol: str, quantity: float) -> float:
        sym_info = self.mt5.symbol_info(symbol)
        if sym_info is None:
            return round(quantity, 2)
        step = float(getattr(sym_info, "volume_step", 0.01) or 0.01)
        vmin = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
        vmax = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
        steps = round(quantity / step)
        vol = max(vmin, min(vmax, round(steps * step, 8)))
        return vol

    def place_order(
        self,
        symbol: str,
        side: Side,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        strategy_id: str = "",
    ) -> Order:
        self.mt5.symbol_select(symbol, True)
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"MT5 symbol_info_tick({symbol}) failed: {self.mt5.last_error()}")

        vol = self._normalize_volume(symbol, quantity)
        exec_price = (
            price
            if price is not None and order_type == OrderType.LIMIT
            else (float(tick.ask) if side == Side.BUY else float(tick.bid))
        )
        mt5_type = (
            (self.mt5.ORDER_TYPE_BUY if side == Side.BUY else self.mt5.ORDER_TYPE_SELL)
            if order_type == OrderType.MARKET
            else (self.mt5.ORDER_TYPE_BUY_LIMIT if side == Side.BUY else self.mt5.ORDER_TYPE_SELL_LIMIT)
        )
        action = (
            self.mt5.TRADE_ACTION_DEAL
            if order_type == OrderType.MARKET
            else self.mt5.TRADE_ACTION_PENDING
        )
        request: dict[str, Any] = {
            "action": action,
            "symbol": symbol,
            "volume": vol,
            "type": mt5_type,
            "price": exec_price,
            "deviation": self.settings.mt5_deviation,
            "magic": self.settings.mt5_magic,
            "comment": strategy_id[:31] if strategy_id else "ag_trader",
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }
        if stop_loss is not None:
            request["sl"] = float(stop_loss)
        if take_profit is not None:
            request["tp"] = float(take_profit)

        result = self.mt5.order_send(request)
        done_code = getattr(self.mt5, "TRADE_RETCODE_DONE", 10009)
        if result is None or getattr(result, "retcode", -1) != done_code:
            logger.error("MT5 order_send rejected: %s", result)
            return Order(
                order_id=f"mt5-rej-{uuid4().hex[:8]}",
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=vol,
                price=exec_price,
                status=OrderStatus.REJECTED,
                strategy_id=strategy_id,
            )

        order_id = str(getattr(result, "order", f"mt5-{uuid4().hex[:10]}"))
        filled_px = float(getattr(result, "price", exec_price) or exec_price)
        status = OrderStatus.FILLED if order_type == OrderType.MARKET else OrderStatus.OPEN
        order = Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=vol,
            price=exec_price,
            status=status,
            filled_price=filled_px if status == OrderStatus.FILLED else None,
            strategy_id=strategy_id,
        )
        self.orders[order_id] = order
        return order

    def cancel_order(self, order_id: str, symbol: str | None = None) -> bool:
        request = {
            "action": self.mt5.TRADE_ACTION_REMOVE,
            "order": int(order_id),
        }
        res = self.mt5.order_send(request)
        done_code = getattr(self.mt5, "TRADE_RETCODE_DONE", 10009)
        ok = res is not None and getattr(res, "retcode", -1) == done_code
        if ok and order_id in self.orders:
            self.orders[order_id].status = OrderStatus.CANCELLED
            self.orders[order_id].updated_at = utcnow()
        return ok

    def cancel_all_orders(self) -> int:
        open_orders = self.mt5.orders_get() or []
        cancelled = 0
        for raw in open_orders:
            if self.cancel_order(str(raw.ticket), str(raw.symbol)):
                cancelled += 1
        return cancelled

    def update_market_price(self, symbol: str, price: float) -> list[TradeRecord]:
        self.market_prices[symbol] = price
        positions = self.get_positions()
        pos = positions.get(symbol)
        if pos is None:
            return []

        prev_sl = pos.stop_loss
        self.risk_engine.update_trailing_stop(pos, price)
        self._trailing_state[symbol] = pos

        # Push updated stop-loss directly to the Headway MT5 server
        if pos.stop_loss is not None and pos.stop_loss != prev_sl:
            raw_positions = self.mt5.positions_get(symbol=symbol) or []
            for raw in raw_positions:
                self.mt5.order_send(
                    {
                        "action": self.mt5.TRADE_ACTION_SLTP,
                        "symbol": symbol,
                        "position": raw.ticket,
                        "sl": float(pos.stop_loss),
                        "tp": float(pos.take_profit or 0.0),
                    }
                )
        return []

    def liquidate_all(self, reason: str = "KILL_SWITCH") -> list[TradeRecord]:
        self.cancel_all_orders()
        raw_positions = self.mt5.positions_get() or []
        buy_type = getattr(self.mt5, "POSITION_TYPE_BUY", 0)
        closed: list[TradeRecord] = []
        for raw in raw_positions:
            sym = str(raw.symbol)
            is_buy = raw.type == buy_type
            close_side = Side.SELL if is_buy else Side.BUY
            tick = self.mt5.symbol_info_tick(sym)
            close_px = (
                float(tick.bid if is_buy else tick.ask)
                if tick is not None
                else float(raw.price_current)
            )
            res = self.mt5.order_send(
                {
                    "action": self.mt5.TRADE_ACTION_DEAL,
                    "symbol": sym,
                    "volume": float(raw.volume),
                    "type": self.mt5.ORDER_TYPE_SELL if is_buy else self.mt5.ORDER_TYPE_BUY,
                    "position": raw.ticket,
                    "price": close_px,
                    "deviation": self.settings.mt5_deviation,
                    "magic": self.settings.mt5_magic,
                    "comment": reason[:31],
                    "type_time": self.mt5.ORDER_TIME_GTC,
                    "type_filling": self.mt5.ORDER_FILLING_IOC,
                }
            )
            done_code = getattr(self.mt5, "TRADE_RETCODE_DONE", 10009)
            if res is not None and getattr(res, "retcode", -1) == done_code:
                entry = float(raw.price_open)
                qty = float(raw.volume)
                pnl = (close_px - entry) * qty if is_buy else (entry - close_px) * qty
                closed.append(
                    TradeRecord(
                        trade_id=f"trd-{uuid4().hex[:12]}",
                        symbol=sym,
                        side=Side.BUY if is_buy else Side.SELL,
                        quantity=qty,
                        entry_price=entry,
                        exit_price=close_px,
                        realized_pnl=round(pnl, 8),
                        fee_usd=0.0,
                        strategy_id=str(getattr(raw, "comment", "")),
                        exit_reason=reason,
                    )
                )
        self._trailing_state.clear()
        return closed

    def withdraw_to_wallet(
        self,
        amount: float,
        address: str,
        asset: str = "USDT",
        network: str = "",
        tag: str = "",
    ) -> WithdrawalRecord:
        # MT5 is a trading terminal protocol and does not expose a withdrawal API.
        logger.warning(
            "Headway MT5 cannot initiate withdrawals programmatically. "
            "Withdraw $%.2f %s to %s (%s) via the Headway Client Area.",
            amount,
            asset,
            address,
            network or "default",
        )
        return WithdrawalRecord(
            withdrawal_id=f"wd-manual-{uuid4().hex[:8]}",
            asset=asset,
            amount=amount,
            address=address,
            network=network,
            status="MANUAL_ACTION_REQUIRED",
            error="Headway MT5 has no programmatic withdrawal API; complete withdrawal in Headway Client Area.",
        )


def create_broker(settings: Settings, risk_engine: AsymmetricRiskEngine) -> BrokerAdapter:
    """Factory returning HeadwayMT5BrokerAdapter, LiveCCXTBrokerAdapter, or PaperBrokerAdapter."""
    if settings.mode == "LIVE":
        if settings.broker_type == "MT5":
            return HeadwayMT5BrokerAdapter(settings=settings, risk_engine=risk_engine)
        return LiveCCXTBrokerAdapter(settings=settings, risk_engine=risk_engine)
    return PaperBrokerAdapter(settings=settings, risk_engine=risk_engine)
