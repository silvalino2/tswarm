"""Unit tests for LiveCCXTBrokerAdapter (with mock CCXT client) and PaperBrokerAdapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from trading_system.broker import HeadwayMT5BrokerAdapter, LiveCCXTBrokerAdapter, PaperBrokerAdapter
from trading_system.config import Settings
from trading_system.models import OrderStatus, OrderType, Side
from trading_system.risk_engine import AsymmetricRiskEngine


class FakeCCXTExchange:
    """Minimal CCXT-compatible exchange client to verify real live-adapter calls."""

    def __init__(self, initial_usdt: float = 50.0) -> None:
        self.markets_loaded = False
        self.free_usdt = initial_usdt
        self.base_holdings: dict[str, float] = {}
        self.open_orders: list[dict[str, Any]] = []
        self.created_orders: list[dict[str, Any]] = []
        self.withdrawals: list[dict[str, Any]] = []
        self.ticker_prices: dict[str, float] = {"BTC/USDT": 50000.0, "ETH/USDT": 3000.0}

    def load_markets(self) -> dict[str, Any]:
        self.markets_loaded = True
        return {"BTC/USDT": {}, "ETH/USDT": {}}

    def fetch_balance(self) -> dict[str, Any]:
        total: dict[str, float] = {"USDT": self.free_usdt}
        free: dict[str, float] = {"USDT": self.free_usdt}
        for base, qty in self.base_holdings.items():
            total[base] = qty
            free[base] = qty
        return {"free": free, "total": total, "USDT": {"free": self.free_usdt, "total": self.free_usdt}}

    def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        return {"last": self.ticker_prices[symbol]}

    def fetch_ohlcv(self, symbol: str, timeframe: str = "5m", limit: int = 200) -> list[list[float]]:
        px = self.ticker_prices.get(symbol, 100.0)
        return [[1700000000000 + i * 60000, px, px * 1.01, px * 0.99, px, 10.0] for i in range(limit)]

    def amount_to_precision(self, _symbol: str, amount: float) -> float:
        return round(amount, 6)

    def price_to_precision(self, _symbol: str, price: float) -> float:
        return round(price, 2)

    def create_order(
        self, symbol: str, type: str, side: str, amount: float, price: float | None = None
    ) -> dict[str, Any]:
        px = price or self.ticker_prices[symbol]
        base = symbol.split("/")[0]
        if side == "buy":
            self.free_usdt -= amount * px
            self.base_holdings[base] = self.base_holdings.get(base, 0.0) + amount
        else:
            self.free_usdt += amount * px
            self.base_holdings[base] = max(0.0, self.base_holdings.get(base, 0.0) - amount)
        rec = {
            "id": f"ccxt-{len(self.created_orders) + 1}",
            "symbol": symbol,
            "type": type,
            "side": side,
            "amount": amount,
            "average": px,
            "status": "closed",
            "fee": {"cost": 0.01},
        }
        self.created_orders.append(rec)
        return rec

    def fetch_open_orders(self, _symbol: str) -> list[dict[str, Any]]:
        return list(self.open_orders)

    def cancel_order(self, order_id: str, _symbol: str | None = None) -> dict[str, Any]:
        self.open_orders = [o for o in self.open_orders if o["id"] != order_id]
        return {"id": order_id, "status": "canceled"}

    def withdraw(
        self, code: str, amount: float, address: str, tag: str | None = None, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.free_usdt -= amount
        rec = {
            "id": f"wd-live-{len(self.withdrawals) + 1}",
            "code": code,
            "amount": amount,
            "address": address,
            "tag": tag,
            "params": params or {},
            "status": "ok",
            "txid": "0xabc123live",
        }
        self.withdrawals.append(rec)
        return rec


def make_paper_broker(initial_cash: float = 100.0) -> PaperBrokerAdapter:
    settings = Settings(
        MODE="PAPER",
        INITIAL_CAPITAL_USD=initial_cash,
        PAPER_FEE_BPS=10.0,
        PAPER_SLIPPAGE_BPS=0.0,
        BREAKEVEN_TRIGGER_PCT=0.02,
        TRAILING_STOP_PCT=0.01,
        BREAKEVEN_FEE_BUFFER_PCT=0.002,
    )
    return PaperBrokerAdapter(settings, AsymmetricRiskEngine(settings), initial_cash_usd=initial_cash)


def test_live_ccxt_adapter_orders_trailing_stop_and_withdrawal() -> None:
    settings = Settings(
        MODE="LIVE",
        EXCHANGE_NAME="binance",
        EXCHANGE_API_KEY="k",
        EXCHANGE_API_SECRET="s",
        WITHDRAWAL_WALLET_ADDRESS="TWalletAddress123",
        WITHDRAWAL_NETWORK="TRC20",
        BREAKEVEN_TRIGGER_PCT=0.02,
        TRAILING_STOP_PCT=0.01,
        BREAKEVEN_FEE_BUFFER_PCT=0.002,
    )
    fake = FakeCCXTExchange(initial_usdt=100.0)
    live = LiveCCXTBrokerAdapter(settings, AsymmetricRiskEngine(settings), exchange_client=fake)

    assert fake.markets_loaded is True
    assert live.get_balance() == pytest.approx(100.0)

    # Buy 0.01 ETH at 3000 ($30)
    ord_buy = live.place_order("ETH/USDT", Side.BUY, 0.01, OrderType.MARKET, price=3000.0)
    assert ord_buy.status == OrderStatus.FILLED
    assert live.get_balance() == pytest.approx(70.0)

    # Rally 3% -> arms trailing stop at 3090 * 0.99 = 3059.10
    assert live.update_market_price("ETH/USDT", 3090.0) == []
    # Drop to 3050 -> triggers trailing stop market sell
    closed = live.update_market_price("ETH/USDT", 3050.0)
    assert len(closed) == 1
    assert closed[0].exit_reason == "TRAILING_STOP"

    # Withdraw balance to wallet
    wd = live.withdraw_to_wallet(
        amount=50.0,
        address=settings.withdrawal_wallet_address,
        asset="USDT",
        network="TRC20",
    )
    assert wd.status == "ok"
    assert wd.tx_id == "0xabc123live"
    assert fake.withdrawals[0]["address"] == "TWalletAddress123"
    assert fake.withdrawals[0]["params"]["network"] == "TRC20"


class FakeMT5Client:
    """Minimal MetaTrader5-compatible client for testing HeadwayMT5BrokerAdapter."""

    TIMEFRAME_M5 = 5
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TYPE_BUY_LIMIT = 2
    ORDER_TYPE_SELL_LIMIT = 3
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_PENDING = 5
    TRADE_ACTION_SLTP = 6
    TRADE_ACTION_REMOVE = 8
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    TRADE_RETCODE_DONE = 10009

    def __init__(self) -> None:
        self.logged_in = False
        self.sent_requests: list[dict[str, Any]] = []
        self.open_positions: list[Any] = []
        self.balance = 25.0
        self.equity = 25.0

    def initialize(self, path: str = "") -> bool:
        return True

    def login(self, login: int, password: str, server: str) -> bool:
        self.logged_in = bool(login and password and server == "Headway-Real")
        return self.logged_in

    def last_error(self) -> tuple[int, str]:
        return (0, "OK")

    def account_info(self) -> Any:
        return SimpleNamespace(login=123456, server="Headway-Real", balance=self.balance, equity=self.equity)

    def symbol_select(self, _symbol: str, _enable: bool) -> bool:
        return True

    def symbol_info(self, _symbol: str) -> Any:
        return SimpleNamespace(volume_step=0.01, volume_min=0.01, volume_max=100.0)

    def symbol_info_tick(self, _symbol: str) -> Any:
        return SimpleNamespace(ask=1.1000, bid=1.0998)

    def copy_rates_from_pos(self, _symbol: str, _tf: int, _start: int, count: int) -> list[dict[str, float]]:
        return [{"close": 1.1000 + i * 0.0001} for i in range(count)]

    def positions_get(self, symbol: str | None = None) -> list[Any]:
        if symbol is None:
            return list(self.open_positions)
        return [p for p in self.open_positions if p.symbol == symbol]

    def orders_get(self) -> list[Any]:
        return []

    def order_send(self, request: dict[str, Any]) -> Any:
        self.sent_requests.append(request)
        if request["action"] == self.TRADE_ACTION_DEAL:
            if "position" in request:
                self.open_positions = [p for p in self.open_positions if p.ticket != request["position"]]
            else:
                self.open_positions.append(
                    SimpleNamespace(
                        ticket=777,
                        symbol=request["symbol"],
                        type=self.POSITION_TYPE_BUY,
                        volume=request["volume"],
                        price_open=request["price"],
                        price_current=request["price"],
                        sl=request.get("sl", 0.0),
                        tp=request.get("tp", 0.0),
                        comment=request.get("comment", ""),
                    )
                )
        elif request["action"] == self.TRADE_ACTION_SLTP:
            for p in self.open_positions:
                if p.ticket == request["position"]:
                    p.sl = request["sl"]
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=777, price=request.get("price", 1.1))


def test_headway_mt5_adapter_orders_sltp_liquidation_and_withdrawal() -> None:
    settings = Settings(
        MODE="LIVE",
        BROKER_TYPE="MT5",
        MT5_LOGIN=123456,
        MT5_PASSWORD="secret",
        MT5_SERVER="Headway-Real",
        BREAKEVEN_TRIGGER_PCT=0.02,
        TRAILING_STOP_PCT=0.01,
        BREAKEVEN_FEE_BUFFER_PCT=0.002,
    )
    fake_mt5 = FakeMT5Client()
    mt5_broker = HeadwayMT5BrokerAdapter(settings, AsymmetricRiskEngine(settings), mt5_client=fake_mt5)

    assert fake_mt5.logged_in is True
    assert mt5_broker.get_balance() == pytest.approx(25.0)
    assert len(mt5_broker.fetch_ohlcv("EURUSD", limit=20)) == 20

    # Open 0.01 lot EURUSD BUY
    ord_res = mt5_broker.place_order("EURUSD", Side.BUY, 0.01, OrderType.MARKET, stop_loss=1.08)
    assert ord_res.status == OrderStatus.FILLED

    # Price rallies 3% -> trailing stop updates and pushes TRADE_ACTION_SLTP to MT5
    mt5_broker.update_market_price("EURUSD", 1.133)
    sltp_calls = [r for r in fake_mt5.sent_requests if r["action"] == FakeMT5Client.TRADE_ACTION_SLTP]
    assert len(sltp_calls) == 1
    assert sltp_calls[0]["sl"] > 1.10

    # Liquidate closes open MT5 position
    closed = mt5_broker.liquidate_all("TARGET_REACHED")
    assert len(closed) == 1
    assert mt5_broker.get_positions() == {}

    # Withdrawal honestly reports MANUAL_ACTION_REQUIRED
    wd = mt5_broker.withdraw_to_wallet(25.0, "TWalletAddress123", asset="USDT", network="TRC20")
    assert wd.status == "MANUAL_ACTION_REQUIRED"


def test_place_cancel_and_balance() -> None:
    broker = make_paper_broker(100.0)
    broker.set_price("BTC/USDT", 50.0)

    limit_ord = broker.place_order("BTC/USDT", Side.BUY, 1.0, OrderType.LIMIT, price=45.0)
    assert limit_ord.status == OrderStatus.OPEN
    assert broker.cancel_order(limit_ord.order_id) is True
    assert broker.orders[limit_ord.order_id].status == OrderStatus.CANCELLED

    mkt_ord = broker.place_order("BTC/USDT", Side.BUY, 1.0, OrderType.MARKET, stop_loss=48.0)
    assert mkt_ord.status == OrderStatus.FILLED
    assert broker.get_balance() == pytest.approx(100.0 - 50.0 - 0.05)
    assert "BTC/USDT" in broker.get_positions()


def test_trailing_stop_closes_position_in_profit() -> None:
    broker = make_paper_broker(100.0)
    broker.set_price("ETH/USDT", 100.0)
    broker.place_order("ETH/USDT", Side.BUY, 0.5, OrderType.MARKET, stop_loss=97.0)

    closed = broker.update_market_price("ETH/USDT", 104.0)
    assert closed == []
    assert broker.get_positions()["ETH/USDT"].breakeven_armed is True

    closed = broker.update_market_price("ETH/USDT", 102.90)
    assert len(closed) == 1
    assert closed[0].exit_reason == "TRAILING_STOP"
    assert closed[0].realized_pnl > 0.0
    assert broker.get_positions() == {}


def test_liquidate_all_cancels_orders_and_closes_positions() -> None:
    broker = make_paper_broker(100.0)
    broker.set_price("SOL/USDT", 20.0)
    broker.place_order("SOL/USDT", Side.BUY, 1.0, OrderType.MARKET, stop_loss=18.0)
    broker.place_order("SOL/USDT", Side.BUY, 1.0, OrderType.LIMIT, price=15.0)

    closed = broker.liquidate_all(reason="KILL_SWITCH")
    assert len(closed) == 1
    assert closed[0].exit_reason == "KILL_SWITCH"
    assert broker.get_positions() == {}
    assert all(o.status != OrderStatus.OPEN for o in broker.orders.values())
