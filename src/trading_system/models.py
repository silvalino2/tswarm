"""Shared domain models for the hierarchical multi-agent trading system."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


class OrderStatus(str, Enum):
    OPEN = "OPEN"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class SystemStatus(str, Enum):
    RUNNING = "RUNNING"
    HALTED_KILL_SWITCH = "HALTED_KILL_SWITCH"
    HALTED_BUDGET = "HALTED_BUDGET"
    HALTED_DEADLINE = "HALTED_DEADLINE"
    TARGET_REACHED = "TARGET_REACHED"


class TerminationOutcome(str, Enum):
    DONE = "DONE"
    NOT_DONE = "NOT_DONE"


class Order(BaseModel):
    order_id: str
    symbol: str
    side: Side
    order_type: OrderType = OrderType.MARKET
    quantity: float = Field(gt=0.0)
    price: float | None = None
    stop_price: float | None = None
    status: OrderStatus = OrderStatus.OPEN
    filled_price: float | None = None
    fee_usd: float = 0.0
    strategy_id: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class Position(BaseModel):
    symbol: str
    side: Side
    quantity: float = Field(gt=0.0)
    entry_price: float = Field(gt=0.0)
    current_price: float = Field(gt=0.0)
    stop_loss: float | None = None
    take_profit: float | None = None
    highest_price: float = Field(gt=0.0)
    lowest_price: float = Field(gt=0.0)
    breakeven_armed: bool = False
    strategy_id: str = ""
    opened_at: datetime = Field(default_factory=utcnow)

    def unrealized_pnl(self, price: float | None = None) -> float:
        mark = price if price is not None else self.current_price
        if self.side == Side.BUY:
            return (mark - self.entry_price) * self.quantity
        return (self.entry_price - mark) * self.quantity

    def notional_value(self, price: float | None = None) -> float:
        mark = price if price is not None else self.current_price
        return mark * self.quantity


class TradeRecord(BaseModel):
    trade_id: str
    symbol: str
    side: Side
    quantity: float
    entry_price: float
    exit_price: float
    realized_pnl: float
    fee_usd: float
    strategy_id: str
    exit_reason: str
    closed_at: datetime = Field(default_factory=utcnow)


class WithdrawalRecord(BaseModel):
    withdrawal_id: str
    asset: str
    amount: float
    address: str
    network: str = ""
    status: str
    tx_id: str = ""
    error: str = ""
    created_at: datetime = Field(default_factory=utcnow)


class StrategyCandidate(BaseModel):
    strategy_id: str
    name: str
    symbol: str
    fast_window: int = Field(ge=2)
    slow_window: int = Field(ge=3)
    rsi_period: int = Field(default=14, ge=2)
    rsi_overbought: float = Field(default=70.0, gt=50.0, le=95.0)
    rsi_oversold: float = Field(default=30.0, ge=5.0, lt=50.0)
    stop_loss_pct: float = Field(default=0.02, gt=0.001, lt=0.5)
    take_profit_pct: float = Field(default=0.04, gt=0.002, lt=2.0)
    generation: int = 1
    code: str = ""
    version_hash: str = ""
    promoted: bool = False
    created_at: datetime = Field(default_factory=utcnow)


class ValidationReport(BaseModel):
    strategy_id: str
    symbol: str
    passed: bool
    in_sample_sharpe: float
    out_of_sample_sharpe: float
    out_of_sample_max_drawdown: float
    out_of_sample_profit_factor: float
    out_of_sample_trades: int
    rejection_reasons: list[str] = Field(default_factory=list)
    validated_at: datetime = Field(default_factory=utcnow)


class MasterState(BaseModel):
    run_id: str
    status: SystemStatus = SystemStatus.RUNNING
    initial_capital_usd: float
    target_capital_usd: float
    current_equity_usd: float
    high_water_mark_usd: float
    realized_pnl_usd: float = 0.0
    total_withdrawn_usd: float = 0.0
    api_budget_usd: float
    api_spent_usd: float = 0.0
    active_workers: int = 0
    started_at: datetime = Field(default_factory=utcnow)
    deadline_at: datetime
    promoted_strategy_ids: list[str] = Field(default_factory=list)
    allocated_buffers_usd: dict[str, float] = Field(default_factory=dict)
    halt_reason: str = ""

    @property
    def profit_buffer_usd(self) -> float:
        """Realized profit cushion above initial principal."""
        return max(0.0, self.realized_pnl_usd)

    @property
    def remaining_api_budget_usd(self) -> float:
        return max(0.0, self.api_budget_usd - self.api_spent_usd)

    def remaining_seconds(self, now: datetime | None = None) -> float:
        ref = now or utcnow()
        return max(0.0, (self.deadline_at - ref).total_seconds())


class FinalReport(BaseModel):
    run_id: str
    outcome: TerminationOutcome
    status: SystemStatus
    initial_capital_usd: float
    final_equity_usd: float
    target_capital_usd: float
    realized_pnl_usd: float
    total_withdrawn_usd: float = 0.0
    withdrawals: list[WithdrawalRecord] = Field(default_factory=list)
    return_pct: float
    total_trades: int
    winning_trades: int
    win_rate: float
    strategies_generated: int
    strategies_promoted: int
    api_spent_usd: float
    halt_reason: str
    generated_at: datetime = Field(default_factory=utcnow)
    details: dict[str, Any] = Field(default_factory=dict)
