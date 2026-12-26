"""Strategy Architect Agent (Worker): genetic/RL-style strategy synthesis & sandbox."""

from __future__ import annotations

import ast
import hashlib
import random
from typing import Callable
from uuid import uuid4

import numpy as np

from trading_system.models import StrategyCandidate

_ALLOWED_AST_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.Compare,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.USub,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.Subscript,
    ast.Slice,
    ast.Expr,
)


def _validate_ast_safe(code: str) -> None:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST node in strategy sandbox: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Dunder names are forbidden in strategy sandbox")


def _compute_rsi(prices: list[float], period: int) -> float:
    if len(prices) < period + 1:
        return 50.0
    arr = np.asarray(prices[-(period + 1) :], dtype=float)
    deltas = np.diff(arr)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _sma(prices: list[float], window: int) -> float:
    if len(prices) < window:
        return float(np.mean(prices))
    return float(np.mean(prices[-window:]))


def compile_sandboxed_strategy(code: str) -> Callable[[list[float]], str]:
    """Compile strategy code in a restricted sandbox with zero I/O or import access."""
    _validate_ast_safe(code)
    safe_globals: dict[str, object] = {
        "__builtins__": {"len": len, "min": min, "max": max, "abs": abs},
        "sma": _sma,
        "rsi": _compute_rsi,
    }
    local_ns: dict[str, object] = {}
    exec(compile(code, "<strategy_sandbox>", "exec"), safe_globals, local_ns)  # noqa: S102
    fn = local_ns.get("generate_signal")
    if not callable(fn):
        raise ValueError("Sandboxed strategy must define generate_signal(prices)")
    return fn  # type: ignore[return-value]


def evaluate_sandboxed_strategy(strategy: StrategyCandidate, prices: list[float]) -> str:
    """Execute a candidate strategy's sandboxed code and return BUY, SELL, or HOLD."""
    fn = compile_sandboxed_strategy(strategy.code)
    signal = fn(prices)
    return signal if signal in ("BUY", "SELL", "HOLD") else "HOLD"


class StrategyArchitectAgent:
    """Generates and evolves candidate trading strategies via genetic/RL-style mutation."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    @staticmethod
    def build_strategy_code(
        fast_window: int,
        slow_window: int,
        rsi_period: int,
        rsi_overbought: float,
        rsi_oversold: float,
    ) -> str:
        return (
            "def generate_signal(prices):\n"
            f"    if len(prices) < {slow_window + 1}:\n"
            "        return 'HOLD'\n"
            f"    fast_ma = sma(prices, {fast_window})\n"
            f"    slow_ma = sma(prices, {slow_window})\n"
            f"    momentum = rsi(prices, {rsi_period})\n"
            f"    if fast_ma > slow_ma and momentum < {rsi_overbought}:\n"
            "        return 'BUY'\n"
            f"    if fast_ma < slow_ma and momentum > {rsi_oversold}:\n"
            "        return 'SELL'\n"
            "    return 'HOLD'\n"
        )

    def generate_candidate(
        self,
        symbol: str,
        parent: StrategyCandidate | None = None,
        reward_hint: float = 0.0,
    ) -> StrategyCandidate:
        """Synthesize a new candidate or mutate a parent strategy using RL-style reward hint."""
        if parent is None:
            fast = self._rng.randint(3, 10)
            slow = self._rng.randint(fast + 3, 30)
            rsi_period = self._rng.randint(7, 21)
            rsi_ob = round(self._rng.uniform(62.0, 80.0), 1)
            rsi_os = round(self._rng.uniform(20.0, 38.0), 1)
            sl_pct = round(self._rng.uniform(0.012, 0.035), 4)
            tp_pct = round(self._rng.uniform(0.025, 0.080), 4)
            generation = 1
        else:
            # Smaller mutations when reward_hint is positive (exploitation), larger when negative
            step = 1 if reward_hint > 0.5 else 3
            fast = max(2, parent.fast_window + self._rng.randint(-step, step))
            slow = max(fast + 2, parent.slow_window + self._rng.randint(-step * 2, step * 2))
            rsi_period = max(4, parent.rsi_period + self._rng.randint(-2, 2))
            rsi_ob = min(90.0, max(55.0, round(parent.rsi_overbought + self._rng.uniform(-3, 3), 1)))
            rsi_os = max(10.0, min(45.0, round(parent.rsi_oversold + self._rng.uniform(-3, 3), 1)))
            sl_pct = min(0.08, max(0.008, round(parent.stop_loss_pct + self._rng.uniform(-0.004, 0.004), 4)))
            tp_pct = min(0.15, max(0.015, round(parent.take_profit_pct + self._rng.uniform(-0.008, 0.008), 4)))
            generation = parent.generation + 1

        code = self.build_strategy_code(fast, slow, rsi_period, rsi_ob, rsi_os)
        # Verify code compiles cleanly in sandbox before returning
        compile_sandboxed_strategy(code)
        version_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
        strategy_id = f"strat-{uuid4().hex[:10]}"

        return StrategyCandidate(
            strategy_id=strategy_id,
            name=f"MA({fast}/{slow})_RSI({rsi_period})_g{generation}",
            symbol=symbol,
            fast_window=fast,
            slow_window=slow,
            rsi_period=rsi_period,
            rsi_overbought=rsi_ob,
            rsi_oversold=rsi_os,
            stop_loss_pct=sl_pct,
            take_profit_pct=tp_pct,
            generation=generation,
            code=code,
            version_hash=version_hash,
        )
