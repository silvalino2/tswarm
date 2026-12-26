"""Execution & Risk Agent (Worker): executes promoted strategy signals via BrokerAdapter."""

from __future__ import annotations

from trading_system.agents.strategy_architect import evaluate_sandboxed_strategy
from trading_system.broker import BrokerAdapter
from trading_system.models import MasterState, Order, OrderType, Side, StrategyCandidate
from trading_system.risk_engine import AsymmetricRiskEngine


class ExecutionRiskAgent:
    """Executes promoted strategy signals strictly within Supervisor-assigned capital buffers."""

    def __init__(self, broker: BrokerAdapter, risk_engine: AsymmetricRiskEngine) -> None:
        self.broker = broker
        self.risk_engine = risk_engine

    def execute_signal(
        self,
        state: MasterState,
        strategy: StrategyCandidate,
        price_history: list[float],
    ) -> Order | None:
        """Evaluate strategy on latest prices and submit a risk-sized order if triggered."""
        if not strategy.promoted or not price_history:
            return None

        latest_price = price_history[-1]
        signal = evaluate_sandboxed_strategy(strategy, price_history)
        if signal == "HOLD":
            return None

        positions = self.broker.get_positions()
        existing = positions.get(strategy.symbol)

        if signal == "SELL":
            if existing is not None and existing.side == Side.BUY:
                return self.broker.place_order(
                    symbol=strategy.symbol,
                    side=Side.SELL,
                    quantity=existing.quantity,
                    order_type=OrderType.MARKET,
                    price=latest_price,
                    strategy_id=strategy.strategy_id,
                )
            return None

        # signal == "BUY"
        if existing is not None:
            return None

        allocated_buffer = state.allocated_buffers_usd.get(strategy.strategy_id)
        if allocated_buffer is None or allocated_buffer <= 0.0:
            return None

        sizing = self.risk_engine.compute_position_size(
            state=state,
            entry_price=latest_price,
            stop_loss_pct=strategy.stop_loss_pct,
            allocated_buffer_usd=allocated_buffer,
        )
        if sizing.quantity <= 0.0 or sizing.notional_usd <= 0.0:
            return None

        stop_loss = latest_price * (1.0 - strategy.stop_loss_pct)
        take_profit = latest_price * (1.0 + strategy.take_profit_pct)
        return self.broker.place_order(
            symbol=strategy.symbol,
            side=Side.BUY,
            quantity=sizing.quantity,
            order_type=OrderType.MARKET,
            price=latest_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            strategy_id=strategy.strategy_id,
        )
