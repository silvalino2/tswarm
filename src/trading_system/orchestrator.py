"""Supervisor / Chief of Staff Agent & Hierarchical Worker Orchestration."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, TypedDict

import numpy as np

from trading_system.agents.executor import ExecutionRiskAgent
from trading_system.agents.strategy_architect import StrategyArchitectAgent
from trading_system.agents.validator import BacktestValidatorAgent
from trading_system.broker import (
    BrokerAdapter,
    HeadwayMT5BrokerAdapter,
    LiveCCXTBrokerAdapter,
    PaperBrokerAdapter,
)
from trading_system.config import Settings
from trading_system.models import (
    FinalReport,
    MasterState,
    OrderStatus,
    StrategyCandidate,
    SystemStatus,
    TerminationOutcome,
    ValidationReport,
    WithdrawalRecord,
    utcnow,
)
from trading_system.risk_engine import AntiDriftViolation, AsymmetricRiskEngine
from trading_system.storage import StateStore

try:
    from langgraph.graph import END, StateGraph  # type: ignore[import-not-found]

    _LANGGRAPH_AVAILABLE = True
except ImportError:
    END = "__end__"
    StateGraph = None
    _LANGGRAPH_AVAILABLE = False

logger = logging.getLogger(__name__)


class CycleGraphState(TypedDict):
    """Structured state passed across Supervisor-Worker graph nodes."""

    market_data: dict[str, list[float]]
    candidates: list[StrategyCandidate]
    validations: list[tuple[StrategyCandidate, ValidationReport]]
    halted: bool


class LiveMarketDataFeed:
    """Real-time OHLCV market feed pulling live candles directly from the broker/exchange."""

    def __init__(
        self,
        broker: LiveCCXTBrokerAdapter | HeadwayMT5BrokerAdapter,
        pairs: list[str],
        timeframe: str = "5m",
        limit: int = 200,
    ) -> None:
        self.broker = broker
        self.pairs = pairs
        self.timeframe = timeframe
        self.limit = limit

    def step(self) -> dict[str, list[float]]:
        """Fetch latest live OHLCV close prices for every configured trading pair."""
        data: dict[str, list[float]] = {}
        for pair in self.pairs:
            data[pair] = self.broker.fetch_ohlcv(
                pair, timeframe=self.timeframe, limit=self.limit
            )
        return data


class MarketDataFeed:
    """Deterministic simulated multi-pair price feed (used only in unit tests)."""

    def __init__(self, pairs: list[str], seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)
        self.series: dict[str, list[float]] = {}
        base_prices = {"BTC/USDT": 60000.0, "ETH/USDT": 3000.0, "SOL/USDT": 150.0}
        for pair in pairs:
            start = base_prices.get(pair, 100.0)
            returns = self._rng.normal(loc=0.0012, scale=0.012, size=120)
            prices = [start]
            for r in returns:
                prices.append(round(max(0.01, prices[-1] * (1.0 + float(r))), 6))
            self.series[pair] = prices

    def step(self) -> dict[str, list[float]]:
        for pair, prices in self.series.items():
            ret = float(self._rng.normal(loc=0.001, scale=0.015))
            next_price = round(max(0.01, prices[-1] * (1.0 + ret)), 6)
            prices.append(next_price)
        return {k: list(v) for k, v in self.series.items()}


class SupervisorOrchestrator:
    """Parent Supervisor Agent governing capital, worker swarm caps, and termination."""

    def __init__(
        self,
        settings: Settings,
        store: StateStore,
        broker: BrokerAdapter,
        risk_engine: AsymmetricRiskEngine,
        market_feed: LiveMarketDataFeed | MarketDataFeed | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.broker = broker
        self.risk_engine = risk_engine

        if market_feed is not None:
            self.market_feed: LiveMarketDataFeed | MarketDataFeed = market_feed
        elif isinstance(broker, (LiveCCXTBrokerAdapter, HeadwayMT5BrokerAdapter)):
            self.market_feed = LiveMarketDataFeed(
                broker=broker,
                pairs=settings.pairs_list,
                timeframe=settings.timeframe,
                limit=settings.ohlcv_limit,
            )
        else:
            self.market_feed = MarketDataFeed(settings.pairs_list)

        self.architect = StrategyArchitectAgent()
        self.validator = BacktestValidatorAgent(settings)
        self.executor = ExecutionRiskAgent(broker, risk_engine)

        self.state = self._load_or_init_state()
        self.promoted_strategies: dict[str, StrategyCandidate] = {
            s.strategy_id: s
            for s in self.store.load_strategies(self.state.run_id, promoted_only=True)
        }
        self._graph = self._build_cycle_graph()

    def _load_or_init_state(self) -> MasterState:
        existing = self.store.load_master_state(self.settings.run_id)
        if existing is not None:
            logger.info("Resumed MasterState for run_id=%s", self.settings.run_id)
            if isinstance(self.broker, PaperBrokerAdapter):
                self.broker.cash_usd = existing.current_equity_usd
                self.broker.realized_pnl_usd = existing.realized_pnl_usd
            return existing

        now = utcnow()
        live_equity = (
            self.broker.get_equity()
            if isinstance(self.broker, (LiveCCXTBrokerAdapter, HeadwayMT5BrokerAdapter))
            else self.settings.initial_capital_usd
        )
        initial_cap = live_equity if live_equity > 0 else self.settings.initial_capital_usd

        state = MasterState(
            run_id=self.settings.run_id,
            initial_capital_usd=initial_cap,
            target_capital_usd=self.settings.target_capital_usd,
            current_equity_usd=initial_cap,
            high_water_mark_usd=initial_cap,
            realized_pnl_usd=0.0,
            api_budget_usd=self.settings.max_api_budget_usd,
            started_at=now,
            deadline_at=self.settings.resolve_deadline(now),
        )
        self.store.save_master_state(state)
        self.store.record_equity_point(state)
        return state

    def _build_cycle_graph(self) -> Any:
        if not _LANGGRAPH_AVAILABLE or StateGraph is None:
            return None

        graph = StateGraph(CycleGraphState)
        graph.add_node("monitor_risk", self._node_monitor_risk)
        graph.add_node("spawn_workers", self._node_spawn_workers)
        graph.add_node("govern_capital", self._node_govern_capital)
        graph.add_node("execute_trades", self._node_execute_trades)

        graph.set_entry_point("monitor_risk")
        graph.add_conditional_edges(
            "monitor_risk",
            lambda s: "halt" if s["halted"] else "continue",
            {"halt": END, "continue": "spawn_workers"},
        )
        graph.add_edge("spawn_workers", "govern_capital")
        graph.add_edge("govern_capital", "execute_trades")
        graph.add_edge("execute_trades", END)
        return graph.compile()

    def _consume_api_budget(self, worker_calls: int) -> int:
        cost_per_call = self.settings.estimated_cost_per_worker_call_usd
        if cost_per_call <= 0.0:
            return worker_calls
        affordable = int(self.state.remaining_api_budget_usd // cost_per_call)
        permitted = min(worker_calls, affordable)
        self.state.api_spent_usd = round(
            self.state.api_spent_usd + (permitted * cost_per_call), 6
        )
        return permitted

    def _node_monitor_risk(self, graph_state: CycleGraphState) -> CycleGraphState:
        market_data = graph_state["market_data"]
        for symbol, prices in market_data.items():
            if not prices:
                continue
            closed = self.broker.update_market_price(symbol, prices[-1])
            for trade in closed:
                self.state.realized_pnl_usd = round(
                    self.state.realized_pnl_usd + trade.realized_pnl, 8
                )
                self.store.save_trade(self.state.run_id, trade)

        equity = self.broker.get_equity()
        self.risk_engine.update_high_water_mark(self.state, equity)
        self.store.record_equity_point(self.state)

        if self.state.current_equity_usd >= self.state.target_capital_usd:
            self.state.status = SystemStatus.TARGET_REACHED
            self.state.halt_reason = (
                f"Target capital reached: ${self.state.current_equity_usd:.2f} "
                f">= ${self.state.target_capital_usd:.2f}"
            )
            graph_state["halted"] = True
            return graph_state

        if self.state.remaining_seconds() <= 0.0:
            self.state.status = SystemStatus.HALTED_DEADLINE
            self.state.halt_reason = "30-day/configured deadline reached"
            graph_state["halted"] = True
            return graph_state

        ks = self.risk_engine.evaluate_kill_switch(self.state)
        if ks.triggered:
            self.state.status = SystemStatus.HALTED_KILL_SWITCH
            self.state.halt_reason = ks.reason
            graph_state["halted"] = True
            return graph_state

        graph_state["halted"] = False
        return graph_state

    def _node_spawn_workers(self, graph_state: CycleGraphState) -> CycleGraphState:
        if self.risk_engine.is_in_drawdown(self.state):
            self.store.log_agent_message(
                self.state.run_id,
                sender="supervisor",
                recipient="architect",
                message_type="ANTI_DRIFT_HOLD",
                content={"reason": "System in drawdown; strategy mutations paused"},
            )
            return graph_state

        pairs = list(graph_state["market_data"].keys())
        desired_tasks = min(len(pairs), self.settings.max_concurrent_workers)
        permitted_tasks = self._consume_api_budget(desired_tasks)

        if permitted_tasks <= 0:
            if not self.promoted_strategies:
                self.state.status = SystemStatus.HALTED_BUDGET
                self.state.halt_reason = "API budget exhausted with no promoted strategies"
                graph_state["halted"] = True
            return graph_state

        def _architect_and_validate(pair: str) -> tuple[StrategyCandidate, ValidationReport]:
            parent = next(
                (s for s in self.promoted_strategies.values() if s.symbol == pair),
                None,
            )
            candidate = self.architect.generate_candidate(
                symbol=pair,
                parent=parent,
                reward_hint=1.0 if self.state.profit_buffer_usd > 0 else 0.0,
            )
            report = self.validator.validate(candidate, graph_state["market_data"][pair])
            return candidate, report

        self.state.active_workers = permitted_tasks
        self.store.save_master_state(self.state)

        validations: list[tuple[StrategyCandidate, ValidationReport]] = []
        try:
            with ThreadPoolExecutor(max_workers=self.settings.max_concurrent_workers) as pool:
                futures = [pool.submit(_architect_and_validate, pairs[i]) for i in range(permitted_tasks)]
                for fut in as_completed(futures):
                    cand, rep = fut.result()
                    validations.append((cand, rep))
                    graph_state["candidates"].append(cand)
        finally:
            self.state.active_workers = 0

        graph_state["validations"] = validations
        return graph_state

    def _node_govern_capital(self, graph_state: CycleGraphState) -> CycleGraphState:
        for candidate, report in graph_state["validations"]:
            self.store.save_strategy(self.state.run_id, candidate)
            self.store.log_agent_message(
                self.state.run_id,
                sender="validator",
                recipient="supervisor",
                message_type="VALIDATION_REPORT",
                content=report.model_dump(mode="json"),
            )
            if not report.passed:
                continue

            try:
                self.risk_engine.assert_strategy_modification_allowed(self.state, report)
            except AntiDriftViolation as exc:
                logger.warning("Promotion blocked by Anti-Drift: %s", exc)
                continue

            candidate.promoted = True
            self.promoted_strategies[candidate.strategy_id] = candidate
            if candidate.strategy_id not in self.state.promoted_strategy_ids:
                self.state.promoted_strategy_ids.append(candidate.strategy_id)
            self.store.save_strategy(self.state.run_id, candidate)

        n_promoted = len(self.promoted_strategies)
        if n_promoted > 0:
            per_strategy_cap = round(self.state.current_equity_usd / n_promoted, 6)
            for sid in self.promoted_strategies:
                self.state.allocated_buffers_usd[sid] = per_strategy_cap

        self.store.save_master_state(self.state)
        return graph_state

    def _node_execute_trades(self, graph_state: CycleGraphState) -> CycleGraphState:
        if graph_state["halted"]:
            return graph_state

        for strategy in list(self.promoted_strategies.values()):
            prices = graph_state["market_data"].get(strategy.symbol, [])
            order = self.executor.execute_signal(self.state, strategy, prices)
            if order is not None:
                self.store.save_order(self.state.run_id, order)
                if order.status == OrderStatus.FILLED:
                    self.store.log_agent_message(
                        self.state.run_id,
                        sender="executor",
                        recipient="supervisor",
                        message_type="ORDER_FILLED",
                        content=order.model_dump(mode="json"),
                    )

        self.state.current_equity_usd = self.broker.get_equity()
        self.risk_engine.update_high_water_mark(self.state, self.state.current_equity_usd)
        self.store.save_master_state(self.state)
        return graph_state

    def run_cycle(self, market_data: dict[str, list[float]] | None = None) -> bool:
        """Execute one Supervisor-Worker cycle. Returns True if system should continue."""
        data = market_data if market_data is not None else self.market_feed.step()
        initial: CycleGraphState = {
            "market_data": data,
            "candidates": [],
            "validations": [],
            "halted": False,
        }

        if self._graph is not None:
            result = self._graph.invoke(initial)
        else:
            s = self._node_monitor_risk(initial)
            if not s["halted"]:
                s = self._node_spawn_workers(s)
                s = self._node_govern_capital(s)
                s = self._node_execute_trades(s)
            result = s

        return not result["halted"] and self.state.status == SystemStatus.RUNNING

    def _execute_auto_withdrawal(self) -> WithdrawalRecord | None:
        """Withdraw available balance to configured wallet address when enabled."""
        if not self.settings.auto_withdraw_on_target:
            return None
        if not self.settings.withdrawal_wallet_address:
            return None

        available = self.broker.get_balance()
        if available < self.settings.min_withdrawal_usd:
            logger.info(
                "Available balance $%.2f < MIN_WITHDRAWAL_USD $%.2f; skipping withdrawal.",
                available,
                self.settings.min_withdrawal_usd,
            )
            return None

        rec = self.broker.withdraw_to_wallet(
            amount=available,
            address=self.settings.withdrawal_wallet_address,
            asset=self.settings.withdrawal_asset,
            network=self.settings.withdrawal_network,
            tag=self.settings.withdrawal_memo_tag,
        )
        self.store.save_withdrawal(self.state.run_id, rec)
        if rec.status not in ("REJECTED", "MANUAL_ACTION_REQUIRED"):
            self.state.total_withdrawn_usd = round(
                self.state.total_withdrawn_usd + rec.amount, 8
            )
        return rec

    def terminate_and_report(self) -> FinalReport:
        """Halt trading, liquidate positions, withdraw to wallet if configured, and report."""
        closed_trades = self.broker.liquidate_all(reason=self.state.status.value)
        for trade in closed_trades:
            self.state.realized_pnl_usd = round(
                self.state.realized_pnl_usd + trade.realized_pnl, 8
            )
            self.store.save_trade(self.state.run_id, trade)

        pre_withdrawal_equity = self.broker.get_equity()
        outcome = (
            TerminationOutcome.DONE
            if pre_withdrawal_equity >= self.state.target_capital_usd
            else TerminationOutcome.NOT_DONE
        )

        if outcome == TerminationOutcome.DONE or self.state.status == SystemStatus.TARGET_REACHED:
            self._execute_auto_withdrawal()

        self.state.current_equity_usd = self.broker.get_equity()
        self.store.save_master_state(self.state)
        self.store.record_equity_point(self.state)

        trades = self.store.load_trades(self.state.run_id)
        withdrawals = self.store.load_withdrawals(self.state.run_id)
        strategies = self.store.load_strategies(self.state.run_id)
        winning = sum(1 for t in trades if t.realized_pnl > 0)
        total_trades = len(trades)
        win_rate = round(winning / total_trades, 4) if total_trades > 0 else 0.0

        ret_pct = (
            ((pre_withdrawal_equity - self.state.initial_capital_usd)
             / self.state.initial_capital_usd)
            * 100.0
        )

        report = FinalReport(
            run_id=self.state.run_id,
            outcome=outcome,
            status=self.state.status,
            initial_capital_usd=self.state.initial_capital_usd,
            final_equity_usd=round(pre_withdrawal_equity, 6),
            target_capital_usd=self.state.target_capital_usd,
            realized_pnl_usd=round(self.state.realized_pnl_usd, 6),
            total_withdrawn_usd=round(self.state.total_withdrawn_usd, 6),
            withdrawals=withdrawals,
            return_pct=round(ret_pct, 2),
            total_trades=total_trades,
            winning_trades=winning,
            win_rate=win_rate,
            strategies_generated=len(strategies),
            strategies_promoted=len(self.promoted_strategies),
            api_spent_usd=round(self.state.api_spent_usd, 4),
            halt_reason=self.state.halt_reason or "Completed run",
        )
        self.store.save_final_report(report)
        return report

    def run_until_halt(
        self,
        max_cycles: int | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> FinalReport:
        """Run autonomously until deadline, target, kill-switch, or max_cycles."""
        cycles = 0
        while self.run_cycle():
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                self.state.status = SystemStatus.HALTED_DEADLINE
                self.state.halt_reason = f"Reached max_cycles={max_cycles}"
                break
            if sleep_fn is not None and self.settings.loop_interval_seconds > 0:
                sleep_fn(self.settings.loop_interval_seconds)

        return self.terminate_and_report()
