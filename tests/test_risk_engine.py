"""Unit tests for the deterministic Asymmetric Risk Engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from trading_system.config import Settings
from trading_system.models import MasterState, Position, Side, ValidationReport
from trading_system.risk_engine import AntiDriftViolation, AsymmetricRiskEngine


def make_settings(**overrides: object) -> Settings:
    return Settings(
        INITIAL_CAPITAL_USD=2.0,
        TARGET_CAPITAL_USD=1000.0,
        BASE_RISK_PCT=0.02,
        PROFIT_BUFFER_RISK_PCT=0.25,
        MAX_RISK_PER_TRADE_PCT=0.15,
        HARD_FLOOR_PCT_OF_INITIAL=0.50,
        MAX_DRAWDOWN_FROM_HWM_PCT=0.25,
        BREAKEVEN_TRIGGER_PCT=0.02,
        TRAILING_STOP_PCT=0.01,
        BREAKEVEN_FEE_BUFFER_PCT=0.002,
        **overrides,
    )


def make_state(**overrides: object) -> MasterState:
    now = datetime.now(timezone.utc)
    defaults = dict(
        run_id="test-run",
        initial_capital_usd=2.0,
        target_capital_usd=1000.0,
        current_equity_usd=2.0,
        high_water_mark_usd=2.0,
        realized_pnl_usd=0.0,
        api_budget_usd=25.0,
        deadline_at=now + timedelta(days=30),
    )
    defaults.update(overrides)
    return MasterState(**defaults)


def test_house_money_scaling_protects_principal_and_scales_profits() -> None:
    engine = AsymmetricRiskEngine(make_settings())

    # No profit buffer: strictly uses base_risk_pct on initial principal ($2 * 2% = $0.04)
    base_state = make_state(current_equity_usd=2.0, high_water_mark_usd=2.0, realized_pnl_usd=0.0)
    base_size = engine.compute_position_size(base_state, entry_price=100.0, stop_loss_pct=0.02)
    assert base_size.used_profit_buffer is False
    assert base_size.risk_budget_usd == pytest.approx(0.04, rel=1e-4)

    # With $8 realized profit ($10 equity, HWM $10): House Money scales aggressively
    profit_state = make_state(
        current_equity_usd=10.0, high_water_mark_usd=10.0, realized_pnl_usd=8.0
    )
    profit_size = engine.compute_position_size(profit_state, entry_price=100.0, stop_loss_pct=0.02)
    assert profit_size.used_profit_buffer is True
    assert profit_size.risk_budget_usd > base_size.risk_budget_usd
    # Capped at max_risk_per_trade_pct * equity = 0.15 * 10 = 1.50
    assert profit_size.risk_budget_usd <= 1.50 + 1e-6


def test_trailing_breakeven_stop_ratchets_monotonically_buy() -> None:
    engine = AsymmetricRiskEngine(make_settings())
    pos = Position(
        symbol="BTC/USDT",
        side=Side.BUY,
        quantity=1.0,
        entry_price=100.0,
        current_price=100.0,
        stop_loss=98.0,
        highest_price=100.0,
        lowest_price=100.0,
    )

    # Below breakeven trigger (1.5% < 2.0%): stop stays at 98.0
    engine.update_trailing_stop(pos, 101.5)
    assert pos.breakeven_armed is False
    assert pos.stop_loss == pytest.approx(98.0)

    # Crosses breakeven trigger (2.5% >= 2.0%): arms BE + fee buffer (100.2) and trails 1% below 102.5 (101.475)
    engine.update_trailing_stop(pos, 102.5)
    assert pos.breakeven_armed is True
    assert pos.stop_loss == pytest.approx(101.475)

    # Price pulls back slightly to 101.8: stop MUST NOT move down
    engine.update_trailing_stop(pos, 101.8)
    assert pos.stop_loss == pytest.approx(101.475)
    assert engine.should_trigger_stop(pos, 101.8) is False

    # Price drops to 101.4: stop triggers
    assert engine.should_trigger_stop(pos, 101.4) is True


def test_kill_switch_triggers_on_hard_floor_and_hwm_drawdown() -> None:
    engine = AsymmetricRiskEngine(make_settings())

    # Healthy state
    ok_state = make_state(current_equity_usd=2.0, high_water_mark_usd=2.0)
    assert engine.evaluate_kill_switch(ok_state).triggered is False

    # Hard floor ($2.0 * 0.50 = $1.00)
    floor_state = make_state(current_equity_usd=1.0, high_water_mark_usd=2.0)
    floor_decision = engine.evaluate_kill_switch(floor_state)
    assert floor_decision.triggered is True
    assert "Hard equity floor" in floor_decision.reason

    # HWM drawdown (HWM $20 -> equity $14.50 => 27.5% drawdown >= 25%)
    dd_state = make_state(current_equity_usd=14.5, high_water_mark_usd=20.0)
    dd_decision = engine.evaluate_kill_switch(dd_state)
    assert dd_decision.triggered is True
    assert "Max drawdown" in dd_decision.reason


def test_anti_drift_rule_blocks_drawdown_and_unvalidated_changes() -> None:
    engine = AsymmetricRiskEngine(make_settings())
    passed_report = ValidationReport(
        strategy_id="strat-1",
        symbol="BTC/USDT",
        passed=True,
        in_sample_sharpe=1.8,
        out_of_sample_sharpe=1.5,
        out_of_sample_max_drawdown=0.10,
        out_of_sample_profit_factor=1.6,
        out_of_sample_trades=15,
    )
    failed_report = ValidationReport(
        strategy_id="strat-2",
        symbol="BTC/USDT",
        passed=False,
        in_sample_sharpe=2.0,
        out_of_sample_sharpe=0.4,
        out_of_sample_max_drawdown=0.30,
        out_of_sample_profit_factor=0.9,
        out_of_sample_trades=12,
        rejection_reasons=["OOS Sharpe below threshold"],
    )

    # Blocked during drawdown even with a passed report
    drawdown_state = make_state(current_equity_usd=9.0, high_water_mark_usd=10.0)
    with pytest.raises(AntiDriftViolation, match="drawdown"):
        engine.assert_strategy_modification_allowed(drawdown_state, passed_report)

    # Blocked when validation failed
    healthy_state = make_state(current_equity_usd=10.0, high_water_mark_usd=10.0)
    with pytest.raises(AntiDriftViolation, match="OOS validation"):
        engine.assert_strategy_modification_allowed(healthy_state, failed_report)

    # Allowed when not in drawdown and OOS validation passed
    engine.assert_strategy_modification_allowed(healthy_state, passed_report)
