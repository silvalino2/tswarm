"""Backtest & Validation Agent (Worker / Auditor): walk-forward OOS validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trading_system.agents.strategy_architect import compile_sandboxed_strategy
from trading_system.config import Settings
from trading_system.models import StrategyCandidate, ValidationReport


@dataclass(frozen=True)
class BacktestMetrics:
    sharpe: float
    max_drawdown: float
    profit_factor: float
    trades: int


class BacktestValidatorAgent:
    """Audits candidate strategies via in-sample backtest + unseen walk-forward validation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _run_backtest(
        self,
        strategy: StrategyCandidate,
        prices: list[float],
    ) -> BacktestMetrics:
        if len(prices) < strategy.slow_window + 5:
            return BacktestMetrics(sharpe=0.0, max_drawdown=1.0, profit_factor=0.0, trades=0)

        signal_fn = compile_sandboxed_strategy(strategy.code)
        fee_rate = self.settings.paper_fee_bps / 10_000.0
        slip_rate = self.settings.paper_slippage_bps / 10_000.0

        equity = 1.0
        peak_equity = 1.0
        max_dd = 0.0
        position_entry: float | None = None
        trade_returns: list[float] = []

        for idx in range(strategy.slow_window + 1, len(prices)):
            window = prices[: idx + 1]
            price = prices[idx]
            sig = signal_fn(window)

            if position_entry is None and sig == "BUY":
                position_entry = price * (1.0 + slip_rate)
            elif position_entry is not None:
                raw_ret = (price - position_entry) / position_entry
                should_exit = (
                    sig == "SELL"
                    or raw_ret <= -strategy.stop_loss_pct
                    or raw_ret >= strategy.take_profit_pct
                )
                if should_exit:
                    exit_price = price * (1.0 - slip_rate)
                    net_ret = ((exit_price - position_entry) / position_entry) - (2.0 * fee_rate)
                    trade_returns.append(net_ret)
                    equity *= 1.0 + net_ret
                    peak_equity = max(peak_equity, equity)
                    dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
                    max_dd = max(max_dd, dd)
                    position_entry = None

        trades = len(trade_returns)
        if trades == 0:
            return BacktestMetrics(sharpe=0.0, max_drawdown=max_dd, profit_factor=0.0, trades=0)

        arr = np.asarray(trade_returns, dtype=float)
        std = float(np.std(arr))
        sharpe = float((np.mean(arr) / std) * np.sqrt(max(trades, 1))) if std > 1e-12 else 0.0

        gross_wins = float(np.sum(arr[arr > 0]))
        gross_losses = float(abs(np.sum(arr[arr < 0])))
        if gross_losses == 0.0:
            profit_factor = 10.0 if gross_wins > 0.0 else 0.0
        else:
            profit_factor = gross_wins / gross_losses

        return BacktestMetrics(
            sharpe=round(sharpe, 4),
            max_drawdown=round(max_dd, 4),
            profit_factor=round(profit_factor, 4),
            trades=trades,
        )

    def validate(
        self,
        strategy: StrategyCandidate,
        price_series: list[float],
    ) -> ValidationReport:
        """Run in-sample backtest followed by walk-forward validation on unseen OOS data."""
        split_idx = int(len(price_series) * self.settings.wf_train_ratio)
        in_sample = price_series[:split_idx]
        out_of_sample = price_series[split_idx:]

        is_metrics = self._run_backtest(strategy, in_sample)
        oos_metrics = self._run_backtest(strategy, out_of_sample)

        reasons: list[str] = []
        if oos_metrics.trades < self.settings.wf_min_trades:
            reasons.append(
                f"OOS trades {oos_metrics.trades} < min {self.settings.wf_min_trades}"
            )
        if oos_metrics.sharpe < self.settings.wf_min_sharpe:
            reasons.append(
                f"OOS Sharpe {oos_metrics.sharpe:.2f} < min {self.settings.wf_min_sharpe:.2f}"
            )
        if oos_metrics.max_drawdown > self.settings.wf_max_drawdown_pct:
            reasons.append(
                f"OOS MaxDD {oos_metrics.max_drawdown:.2%} > max {self.settings.wf_max_drawdown_pct:.2%}"
            )
        if oos_metrics.profit_factor < self.settings.wf_min_profit_factor:
            reasons.append(
                f"OOS ProfitFactor {oos_metrics.profit_factor:.2f} < min {self.settings.wf_min_profit_factor:.2f}"
            )

        return ValidationReport(
            strategy_id=strategy.strategy_id,
            symbol=strategy.symbol,
            passed=len(reasons) == 0,
            in_sample_sharpe=is_metrics.sharpe,
            out_of_sample_sharpe=oos_metrics.sharpe,
            out_of_sample_max_drawdown=oos_metrics.max_drawdown,
            out_of_sample_profit_factor=oos_metrics.profit_factor,
            out_of_sample_trades=oos_metrics.trades,
            rejection_reasons=reasons,
        )
