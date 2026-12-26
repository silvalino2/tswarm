"""Deterministic Asymmetric Risk Engine.

All risk controls are enforced in pure Python—never delegated to LLM judgment.
"""

from __future__ import annotations

from dataclasses import dataclass

from trading_system.config import Settings
from trading_system.models import MasterState, Position, Side, ValidationReport


class AntiDriftViolation(RuntimeError):
    """Raised when a worker attempts an unauthorized strategy mutation."""


@dataclass(frozen=True)
class PositionSizeResult:
    risk_budget_usd: float
    notional_usd: float
    quantity: float
    used_profit_buffer: bool


@dataclass(frozen=True)
class KillSwitchDecision:
    triggered: bool
    reason: str
    drawdown_from_hwm_pct: float
    hard_floor_usd: float


class AsymmetricRiskEngine:
    """Enforces House Money sizing, trailing break-even stops, kill-switch, and anti-drift."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def update_high_water_mark(self, state: MasterState, current_equity: float) -> MasterState:
        """Update equity and high-water mark monotonically."""
        state.current_equity_usd = max(0.0, current_equity)
        if state.current_equity_usd > state.high_water_mark_usd:
            state.high_water_mark_usd = state.current_equity_usd
        return state

    def is_in_drawdown(self, state: MasterState) -> bool:
        """Return True if current equity is below high-water mark."""
        return state.current_equity_usd < state.high_water_mark_usd

    def compute_position_size(
        self,
        state: MasterState,
        entry_price: float,
        stop_loss_pct: float,
        allocated_buffer_usd: float | None = None,
    ) -> PositionSizeResult:
        """Compute position size using House Money scaling.

        Protects initial principal while scaling aggressively from realized profit buffer.
        """
        if entry_price <= 0.0:
            raise ValueError("entry_price must be positive")
        if stop_loss_pct <= 0.0 or stop_loss_pct >= 1.0:
            raise ValueError("stop_loss_pct must be in (0, 1)")

        equity = max(0.0, state.current_equity_usd)
        if equity <= 0.0:
            return PositionSizeResult(0.0, 0.0, 0.0, False)

        # 1. Principal-protected base risk
        protected_base = min(equity, state.initial_capital_usd)
        base_risk_usd = protected_base * self.settings.base_risk_pct

        # 2. House Money scaling strictly from accumulated realized profits
        profit_buffer = state.profit_buffer_usd
        used_profit_buffer = profit_buffer > 0.0
        buffer_risk_usd = profit_buffer * self.settings.profit_buffer_risk_pct

        # Extra proportional boost when equity is at/above High-Water Mark
        if equity >= state.high_water_mark_usd and profit_buffer > 0.0:
            hwm_multiplier = 1.25
        else:
            hwm_multiplier = 1.0

        raw_risk_usd = (base_risk_usd + buffer_risk_usd) * hwm_multiplier

        # 3. Hard ceiling on single-trade risk
        max_allowed_risk = equity * self.settings.max_risk_per_trade_pct
        risk_budget_usd = min(raw_risk_usd, max_allowed_risk)

        # 4. Convert risk budget to notional using stop distance
        notional_usd = risk_budget_usd / stop_loss_pct

        # Cap notional by Supervisor-allocated strategy buffer (if provided) and total equity
        cap_usd = equity if allocated_buffer_usd is None else min(equity, allocated_buffer_usd)
        notional_usd = max(0.0, min(notional_usd, cap_usd))

        quantity = notional_usd / entry_price
        return PositionSizeResult(
            risk_budget_usd=round(risk_budget_usd, 6),
            notional_usd=round(notional_usd, 6),
            quantity=round(quantity, 8),
            used_profit_buffer=used_profit_buffer,
        )

    def update_trailing_stop(self, position: Position, current_price: float) -> Position:
        """Advance trailing break-even stop monotonically in the favorable direction."""
        if current_price <= 0.0:
            raise ValueError("current_price must be positive")

        position.current_price = current_price

        if position.side == Side.BUY:
            if current_price > position.highest_price:
                position.highest_price = current_price

            favorable_move_pct = (current_price - position.entry_price) / position.entry_price
            if not position.breakeven_armed and favorable_move_pct >= self.settings.breakeven_trigger_pct:
                position.breakeven_armed = True
                be_stop = position.entry_price * (1.0 + self.settings.breakeven_fee_buffer_pct)
                position.stop_loss = (
                    be_stop if position.stop_loss is None else max(position.stop_loss, be_stop)
                )

            if position.breakeven_armed:
                trailing_stop = position.highest_price * (1.0 - self.settings.trailing_stop_pct)
                position.stop_loss = (
                    trailing_stop
                    if position.stop_loss is None
                    else max(position.stop_loss, trailing_stop)
                )
        else:
            if current_price < position.lowest_price:
                position.lowest_price = current_price

            favorable_move_pct = (position.entry_price - current_price) / position.entry_price
            if not position.breakeven_armed and favorable_move_pct >= self.settings.breakeven_trigger_pct:
                position.breakeven_armed = True
                be_stop = position.entry_price * (1.0 - self.settings.breakeven_fee_buffer_pct)
                position.stop_loss = (
                    be_stop if position.stop_loss is None else min(position.stop_loss, be_stop)
                )

            if position.breakeven_armed:
                trailing_stop = position.lowest_price * (1.0 + self.settings.trailing_stop_pct)
                position.stop_loss = (
                    trailing_stop
                    if position.stop_loss is None
                    else min(position.stop_loss, trailing_stop)
                )

        return position

    def should_trigger_stop(self, position: Position, current_price: float) -> bool:
        """Return True if current_price breaches the position's stop-loss."""
        if position.stop_loss is None:
            return False
        if position.side == Side.BUY:
            return current_price <= position.stop_loss
        return current_price >= position.stop_loss

    def evaluate_kill_switch(self, state: MasterState) -> KillSwitchDecision:
        """Check hard equity floor and max drawdown from High-Water Mark."""
        hard_floor = state.initial_capital_usd * self.settings.hard_floor_pct_of_initial
        hwm = max(state.high_water_mark_usd, state.initial_capital_usd)
        drawdown_pct = max(0.0, (hwm - state.current_equity_usd) / hwm) if hwm > 0 else 0.0

        if state.current_equity_usd <= hard_floor:
            return KillSwitchDecision(
                triggered=True,
                reason=(
                    f"Hard equity floor breached: equity=${state.current_equity_usd:.4f} "
                    f"<= floor=${hard_floor:.4f}"
                ),
                drawdown_from_hwm_pct=drawdown_pct,
                hard_floor_usd=hard_floor,
            )

        if drawdown_pct >= self.settings.max_drawdown_from_hwm_pct:
            return KillSwitchDecision(
                triggered=True,
                reason=(
                    f"Max drawdown from HWM breached: {drawdown_pct:.2%} "
                    f">= {self.settings.max_drawdown_from_hwm_pct:.2%}"
                ),
                drawdown_from_hwm_pct=drawdown_pct,
                hard_floor_usd=hard_floor,
            )

        return KillSwitchDecision(
            triggered=False,
            reason="OK",
            drawdown_from_hwm_pct=drawdown_pct,
            hard_floor_usd=hard_floor,
        )

    def assert_strategy_modification_allowed(
        self,
        state: MasterState,
        validation_report: ValidationReport | None,
    ) -> None:
        """Enforce Anti-Drift Rule: no live mutations during drawdown or without OOS validation."""
        if self.is_in_drawdown(state):
            raise AntiDriftViolation(
                "Anti-Drift Rule: cannot modify live strategy parameters while in drawdown "
                f"(equity=${state.current_equity_usd:.4f} < HWM=${state.high_water_mark_usd:.4f})."
            )
        if validation_report is None or not validation_report.passed:
            reasons = (
                ", ".join(validation_report.rejection_reasons)
                if validation_report and validation_report.rejection_reasons
                else "missing validation report"
            )
            raise AntiDriftViolation(
                f"Anti-Drift Rule: strategy change rejected without passing OOS validation ({reasons})."
            )
