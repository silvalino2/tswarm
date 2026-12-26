"""Integration tests for Supervisor-Worker orchestration, caps, persistence, and withdrawal."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from trading_system.broker import PaperBrokerAdapter
from trading_system.config import Settings
from trading_system.models import (
    StrategyCandidate,
    SystemStatus,
    TerminationOutcome,
    ValidationReport,
)
from trading_system.orchestrator import SupervisorOrchestrator
from trading_system.risk_engine import AsymmetricRiskEngine
from trading_system.storage import StateStore


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    db_file = tmp_path / "test_state.db"
    defaults = dict(
        MODE="PAPER",
        RUN_ID="integ-run-01",
        INITIAL_CAPITAL_USD=2.0,
        TARGET_CAPITAL_USD=1000.0,
        MAX_CONCURRENT_WORKERS=2,
        MAX_API_BUDGET_USD=1.00,
        ESTIMATED_COST_PER_WORKER_CALL_USD=0.05,
        LOOP_INTERVAL_SECONDS=0.0,
        TRADING_PAIRS="BTC/USDT,ETH/USDT,SOL/USDT",
        WITHDRAWAL_WALLET_ADDRESS="TTestWalletAddress999",
        WITHDRAWAL_NETWORK="TRC20",
        AUTO_WITHDRAW_ON_TARGET=True,
        MIN_WITHDRAWAL_USD=5.0,
        DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_worker_cap_and_api_budget_enforced(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    store = StateStore(settings.database_url)
    risk = AsymmetricRiskEngine(settings)
    broker = PaperBrokerAdapter(settings, risk)
    orch = SupervisorOrchestrator(settings, store, broker, risk)

    orch.run_cycle()
    assert orch.state.api_spent_usd == 0.10
    assert orch.state.active_workers == 0


def test_state_persists_across_restart(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    store = StateStore(settings.database_url)
    risk = AsymmetricRiskEngine(settings)
    broker = PaperBrokerAdapter(settings, risk)
    orch1 = SupervisorOrchestrator(settings, store, broker, risk)
    orch1.run_cycle()
    spent_after_cycle_1 = orch1.state.api_spent_usd

    broker2 = PaperBrokerAdapter(settings, risk)
    orch2 = SupervisorOrchestrator(settings, store, broker2, risk)
    assert orch2.state.api_spent_usd == spent_after_cycle_1
    assert orch2.state.run_id == "integ-run-01"


def test_deadline_termination_emits_not_done_report(tmp_path: Path) -> None:
    past_deadline = datetime.now(timezone.utc) - timedelta(seconds=10)
    settings = make_settings(tmp_path, DEADLINE_TIMESTAMP=past_deadline.isoformat())
    store = StateStore(settings.database_url)
    risk = AsymmetricRiskEngine(settings)
    broker = PaperBrokerAdapter(settings, risk)
    orch = SupervisorOrchestrator(settings, store, broker, risk)

    report = orch.run_until_halt()
    assert report.outcome == TerminationOutcome.NOT_DONE
    assert report.status == SystemStatus.HALTED_DEADLINE


def test_target_reached_emits_done_report_and_withdraws(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, INITIAL_CAPITAL_USD=2.0, TARGET_CAPITAL_USD=10.0)
    store = StateStore(settings.database_url)
    risk = AsymmetricRiskEngine(settings)
    broker = PaperBrokerAdapter(settings, risk, initial_cash_usd=12.0)
    orch = SupervisorOrchestrator(settings, store, broker, risk)

    report = orch.run_until_halt()
    assert report.outcome == TerminationOutcome.DONE
    assert report.status == SystemStatus.TARGET_REACHED
    assert report.final_equity_usd >= 10.0
    assert report.total_withdrawn_usd == 12.0
    assert len(report.withdrawals) == 1
    assert report.withdrawals[0].address == "TTestWalletAddress999"


def test_walk_forward_gate_blocks_overfit_promotion(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, WF_MIN_SHARPE=5.0, WF_MIN_TRADES=50)
    store = StateStore(settings.database_url)
    risk = AsymmetricRiskEngine(settings)
    broker = PaperBrokerAdapter(settings, risk)
    orch = SupervisorOrchestrator(settings, store, broker, risk)

    cand = orch.architect.generate_candidate("BTC/USDT")
    rep: ValidationReport = orch.validator.validate(cand, orch.market_feed.series["BTC/USDT"])
    assert rep.passed is False
    assert len(rep.rejection_reasons) >= 1
    assert isinstance(cand, StrategyCandidate)
