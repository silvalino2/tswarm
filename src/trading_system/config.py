"""Configuration and guardrails loaded from environment variables."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for the autonomous trading system."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Execution mode (LIVE is the default; PAPER is only for unit tests)
    mode: Literal["LIVE", "PAPER"] = Field(default="LIVE", alias="MODE")
    broker_type: Literal["MT5", "CCXT"] = Field(default="MT5", alias="BROKER_TYPE")
    run_id: str = Field(default="live-run-001", alias="RUN_ID")

    # Headway / MetaTrader 5 Connection (when BROKER_TYPE=MT5)
    mt5_login: int | None = Field(default=None, alias="MT5_LOGIN")
    mt5_password: str = Field(default="", alias="MT5_PASSWORD")
    mt5_server: str = Field(default="Headway-Real", alias="MT5_SERVER")
    mt5_path: str = Field(default="", alias="MT5_PATH")
    mt5_magic: int = Field(default=234000, alias="MT5_MAGIC")
    mt5_deviation: int = Field(default=20, alias="MT5_DEVIATION")

    # Live Exchange Connection
    exchange_name: str = Field(default="binance", alias="EXCHANGE_NAME")
    exchange_api_key: str = Field(default="", alias="EXCHANGE_API_KEY")
    exchange_api_secret: str = Field(default="", alias="EXCHANGE_API_SECRET")
    exchange_passphrase: str = Field(default="", alias="EXCHANGE_PASSPHRASE")
    exchange_sandbox: bool = Field(default=False, alias="EXCHANGE_SANDBOX")
    quote_asset: str = Field(default="USDT", alias="QUOTE_ASSET")
    timeframe: str = Field(default="5m", alias="TIMEFRAME")
    ohlcv_limit: int = Field(default=200, ge=50, le=1000, alias="OHLCV_LIMIT")

    # Withdrawal Wallet Configuration
    withdrawal_wallet_address: str = Field(default="", alias="WITHDRAWAL_WALLET_ADDRESS")
    withdrawal_network: str = Field(default="TRC20", alias="WITHDRAWAL_NETWORK")
    withdrawal_asset: str = Field(default="USDT", alias="WITHDRAWAL_ASSET")
    withdrawal_memo_tag: str = Field(default="", alias="WITHDRAWAL_MEMO_TAG")
    auto_withdraw_on_target: bool = Field(default=True, alias="AUTO_WITHDRAW_ON_TARGET")
    min_withdrawal_usd: float = Field(default=10.0, ge=0.0, alias="MIN_WITHDRAWAL_USD")

    # Capital & target
    initial_capital_usd: float = Field(default=2.0, gt=0.0, alias="INITIAL_CAPITAL_USD")
    target_capital_usd: float = Field(default=1000.0, gt=0.0, alias="TARGET_CAPITAL_USD")
    deadline_days: int = Field(default=30, ge=1, alias="DEADLINE_DAYS")
    deadline_timestamp: datetime | None = Field(default=None, alias="DEADLINE_TIMESTAMP")

    # Asymmetric Risk Engine
    base_risk_pct: float = Field(default=0.02, gt=0.0, le=0.5, alias="BASE_RISK_PCT")
    profit_buffer_risk_pct: float = Field(
        default=0.25, ge=0.0, le=1.0, alias="PROFIT_BUFFER_RISK_PCT"
    )
    max_risk_per_trade_pct: float = Field(
        default=0.15, gt=0.0, le=0.5, alias="MAX_RISK_PER_TRADE_PCT"
    )
    hard_floor_pct_of_initial: float = Field(
        default=0.50, gt=0.0, lt=1.0, alias="HARD_FLOOR_PCT_OF_INITIAL"
    )
    max_drawdown_from_hwm_pct: float = Field(
        default=0.25, gt=0.0, lt=1.0, alias="MAX_DRAWDOWN_FROM_HWM_PCT"
    )
    breakeven_trigger_pct: float = Field(
        default=0.015, gt=0.0, lt=0.5, alias="BREAKEVEN_TRIGGER_PCT"
    )
    trailing_stop_pct: float = Field(
        default=0.010, gt=0.0, lt=0.5, alias="TRAILING_STOP_PCT"
    )
    breakeven_fee_buffer_pct: float = Field(
        default=0.002, ge=0.0, lt=0.1, alias="BREAKEVEN_FEE_BUFFER_PCT"
    )

    # Walk-Forward Validation Gates
    wf_min_sharpe: float = Field(default=1.20, alias="WF_MIN_SHARPE")
    wf_max_drawdown_pct: float = Field(
        default=0.20, gt=0.0, lt=1.0, alias="WF_MAX_DRAWDOWN_PCT"
    )
    wf_min_profit_factor: float = Field(default=1.30, gt=0.0, alias="WF_MIN_PROFIT_FACTOR")
    wf_min_trades: int = Field(default=10, ge=1, alias="WF_MIN_TRADES")
    wf_train_ratio: float = Field(default=0.70, gt=0.1, lt=0.95, alias="WF_TRAIN_RATIO")

    # Supervisor & Worker Swarm
    max_concurrent_workers: int = Field(
        default=4, ge=1, le=32, alias="MAX_CONCURRENT_WORKERS"
    )
    max_api_budget_usd: float = Field(default=25.0, ge=0.0, alias="MAX_API_BUDGET_USD")
    estimated_cost_per_worker_call_usd: float = Field(
        default=0.02, ge=0.0, alias="ESTIMATED_COST_PER_WORKER_CALL_USD"
    )
    loop_interval_seconds: float = Field(
        default=15.0, ge=0.0, alias="LOOP_INTERVAL_SECONDS"
    )
    trading_pairs: str = Field(
        default="BTC/USDT,ETH/USDT,SOL/USDT", alias="TRADING_PAIRS"
    )

    # Database
    database_url: str = Field(
        default="sqlite:///./data/trading_system.db", alias="DATABASE_URL"
    )

    # Simulation fee/slippage (used in backtest validator & optional paper tests)
    paper_fee_bps: float = Field(default=10.0, ge=0.0, alias="PAPER_FEE_BPS")
    paper_slippage_bps: float = Field(default=5.0, ge=0.0, alias="PAPER_SLIPPAGE_BPS")

    # LLM
    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")

    # Runtime
    aws_region: str = Field(default="us-east-1", alias="AWS_REGION")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @field_validator("deadline_timestamp", "mt5_login", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if value == "" or value is None:
            return None
        return value

    @property
    def pairs_list(self) -> list[str]:
        """Return configured trading pairs as a clean list."""
        return [p.strip() for p in self.trading_pairs.split(",") if p.strip()]

    def resolve_deadline(self, start_time: datetime | None = None) -> datetime:
        """Return UTC deadline timestamp."""
        if self.deadline_timestamp is not None:
            dt = self.deadline_timestamp
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        base = start_time or datetime.now(timezone.utc)
        return base + timedelta(days=self.deadline_days)
