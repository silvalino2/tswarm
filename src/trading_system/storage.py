"""Lightweight SQLAlchemy persistence layer (SQLite locally, PostgreSQL/RDS on AWS)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from trading_system.models import (
    FinalReport,
    MasterState,
    Order,
    StrategyCandidate,
    TradeRecord,
    WithdrawalRecord,
    utcnow,
)


class Base(DeclarativeBase):
    pass


class SystemStateRow(Base):
    __tablename__ = "system_state"

    run_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class OrderRow(Base):
    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    symbol: Mapped[str] = mapped_column(String(32))
    side: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(16))
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TradeRow(Base):
    __tablename__ = "trades"

    trade_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    symbol: Mapped[str] = mapped_column(String(32))
    realized_pnl: Mapped[float] = mapped_column(Float)
    strategy_id: Mapped[str] = mapped_column(String(64))
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    closed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WithdrawalRow(Base):
    __tablename__ = "withdrawals"

    withdrawal_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    asset: Mapped[str] = mapped_column(String(16))
    amount: Mapped[float] = mapped_column(Float)
    address: Mapped[str] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(32))
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EquityCurveRow(Base):
    __tablename__ = "equity_curve"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    equity_usd: Mapped[float] = mapped_column(Float)
    high_water_mark_usd: Mapped[float] = mapped_column(Float)
    realized_pnl_usd: Mapped[float] = mapped_column(Float)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class StrategyRow(Base):
    __tablename__ = "strategies"

    strategy_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    symbol: Mapped[str] = mapped_column(String(32))
    promoted: Mapped[int] = mapped_column(Integer, default=0)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AgentMessageRow(Base):
    __tablename__ = "agent_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    sender: Mapped[str] = mapped_column(String(64))
    recipient: Mapped[str] = mapped_column(String(64))
    message_type: Mapped[str] = mapped_column(String(64))
    content_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FinalReportRow(Base):
    __tablename__ = "final_reports"

    run_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    outcome: Mapped[str] = mapped_column(String(16))
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class StateStore:
    """Durable state repository surviving container restarts."""

    def __init__(self, database_url: str) -> None:
        if database_url.startswith("sqlite:///"):
            db_path = database_url.replace("sqlite:///", "", 1)
            if db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def save_master_state(self, state: MasterState) -> None:
        with self.SessionLocal() as session:
            row = session.get(SystemStateRow, state.run_id)
            payload = state.model_dump_json()
            if row is None:
                row = SystemStateRow(run_id=state.run_id, payload_json=payload, updated_at=utcnow())
                session.add(row)
            else:
                row.payload_json = payload
                row.updated_at = utcnow()
            session.commit()

    def load_master_state(self, run_id: str) -> MasterState | None:
        with self.SessionLocal() as session:
            row = session.get(SystemStateRow, run_id)
            if row is None:
                return None
            return MasterState.model_validate_json(row.payload_json)

    def record_equity_point(self, state: MasterState) -> None:
        with self.SessionLocal() as session:
            session.add(
                EquityCurveRow(
                    run_id=state.run_id,
                    equity_usd=state.current_equity_usd,
                    high_water_mark_usd=state.high_water_mark_usd,
                    realized_pnl_usd=state.realized_pnl_usd,
                    recorded_at=utcnow(),
                )
            )
            session.commit()

    def save_order(self, run_id: str, order: Order) -> None:
        with self.SessionLocal() as session:
            row = session.get(OrderRow, order.order_id)
            payload = order.model_dump_json()
            if row is None:
                session.add(
                    OrderRow(
                        order_id=order.order_id,
                        run_id=run_id,
                        symbol=order.symbol,
                        side=order.side.value,
                        status=order.status.value,
                        payload_json=payload,
                        created_at=order.created_at,
                    )
                )
            else:
                row.status = order.status.value
                row.payload_json = payload
            session.commit()

    def save_trade(self, run_id: str, trade: TradeRecord) -> None:
        with self.SessionLocal() as session:
            if session.get(TradeRow, trade.trade_id) is None:
                session.add(
                    TradeRow(
                        trade_id=trade.trade_id,
                        run_id=run_id,
                        symbol=trade.symbol,
                        realized_pnl=trade.realized_pnl,
                        strategy_id=trade.strategy_id,
                        payload_json=trade.model_dump_json(),
                        closed_at=trade.closed_at,
                    )
                )
                session.commit()

    def load_trades(self, run_id: str) -> list[TradeRecord]:
        with self.SessionLocal() as session:
            stmt = select(TradeRow).where(TradeRow.run_id == run_id).order_by(TradeRow.closed_at)
            rows = session.scalars(stmt).all()
            return [TradeRecord.model_validate_json(r.payload_json) for r in rows]

    def save_withdrawal(self, run_id: str, withdrawal: WithdrawalRecord) -> None:
        with self.SessionLocal() as session:
            if session.get(WithdrawalRow, withdrawal.withdrawal_id) is None:
                session.add(
                    WithdrawalRow(
                        withdrawal_id=withdrawal.withdrawal_id,
                        run_id=run_id,
                        asset=withdrawal.asset,
                        amount=withdrawal.amount,
                        address=withdrawal.address,
                        status=withdrawal.status,
                        payload_json=withdrawal.model_dump_json(),
                        created_at=withdrawal.created_at,
                    )
                )
                session.commit()

    def load_withdrawals(self, run_id: str) -> list[WithdrawalRecord]:
        with self.SessionLocal() as session:
            stmt = (
                select(WithdrawalRow)
                .where(WithdrawalRow.run_id == run_id)
                .order_by(WithdrawalRow.created_at)
            )
            rows = session.scalars(stmt).all()
            return [WithdrawalRecord.model_validate_json(r.payload_json) for r in rows]

    def save_strategy(self, run_id: str, strategy: StrategyCandidate) -> None:
        with self.SessionLocal() as session:
            row = session.get(StrategyRow, strategy.strategy_id)
            payload = strategy.model_dump_json()
            if row is None:
                session.add(
                    StrategyRow(
                        strategy_id=strategy.strategy_id,
                        run_id=run_id,
                        symbol=strategy.symbol,
                        promoted=1 if strategy.promoted else 0,
                        payload_json=payload,
                        created_at=strategy.created_at,
                    )
                )
            else:
                row.promoted = 1 if strategy.promoted else 0
                row.payload_json = payload
            session.commit()

    def load_strategies(self, run_id: str, promoted_only: bool = False) -> list[StrategyCandidate]:
        with self.SessionLocal() as session:
            stmt = select(StrategyRow).where(StrategyRow.run_id == run_id)
            if promoted_only:
                stmt = stmt.where(StrategyRow.promoted == 1)
            rows = session.scalars(stmt).all()
            return [StrategyCandidate.model_validate_json(r.payload_json) for r in rows]

    def log_agent_message(
        self,
        run_id: str,
        sender: str,
        recipient: str,
        message_type: str,
        content: dict[str, Any],
    ) -> None:
        with self.SessionLocal() as session:
            session.add(
                AgentMessageRow(
                    run_id=run_id,
                    sender=sender,
                    recipient=recipient,
                    message_type=message_type,
                    content_json=json.dumps(content, default=str),
                    created_at=utcnow(),
                )
            )
            session.commit()

    def save_final_report(self, report: FinalReport) -> None:
        with self.SessionLocal() as session:
            row = session.get(FinalReportRow, report.run_id)
            payload = report.model_dump_json()
            if row is None:
                session.add(
                    FinalReportRow(
                        run_id=report.run_id,
                        outcome=report.outcome.value,
                        payload_json=payload,
                        generated_at=report.generated_at,
                    )
                )
            else:
                row.outcome = report.outcome.value
                row.payload_json = payload
            session.commit()
