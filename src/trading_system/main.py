"""Container entrypoint for the autonomous live multi-agent trading system."""

from __future__ import annotations

import logging
import signal
import sys
import time

from trading_system.broker import create_broker
from trading_system.config import Settings
from trading_system.models import SystemStatus
from trading_system.orchestrator import SupervisorOrchestrator
from trading_system.risk_engine import AsymmetricRiskEngine
from trading_system.storage import StateStore


def main() -> int:
    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("trading_system.main")

    if settings.mode == "LIVE":
        if settings.broker_type == "CCXT":
            if not settings.exchange_api_key or not settings.exchange_api_secret:
                logger.error(
                    "BROKER_TYPE=CCXT requires EXCHANGE_API_KEY and EXCHANGE_API_SECRET."
                )
                return 1
            if settings.auto_withdraw_on_target and not settings.withdrawal_wallet_address:
                logger.error(
                    "AUTO_WITHDRAW_ON_TARGET=true requires WITHDRAWAL_WALLET_ADDRESS to be set."
                )
                return 1

    store = StateStore(settings.database_url)
    risk_engine = AsymmetricRiskEngine(settings)
    broker = create_broker(settings, risk_engine)
    orchestrator = SupervisorOrchestrator(
        settings=settings,
        store=store,
        broker=broker,
        risk_engine=risk_engine,
    )

    shutdown_requested = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal shutdown_requested
        logger.warning("Received signal %s; persisting state for graceful shutdown.", signum)
        shutdown_requested = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    logger.info(
        "Starting autonomous trading system | run_id=%s mode=%s exchange=%s target=$%.2f wallet=%s",
        settings.run_id,
        settings.mode,
        settings.exchange_name,
        settings.target_capital_usd,
        settings.withdrawal_wallet_address or "(not set)",
    )

    while not shutdown_requested and orchestrator.run_cycle():
        if settings.loop_interval_seconds > 0:
            time.sleep(settings.loop_interval_seconds)

    if shutdown_requested:
        orchestrator.state.status = SystemStatus.HALTED_DEADLINE
        orchestrator.state.halt_reason = "Container shutdown signal received"

    report = orchestrator.terminate_and_report()
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
