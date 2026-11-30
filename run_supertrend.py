"""
SuperTrend BTCUSD Paper Trading Runner.
Master Prompt — SuperTrend(10,3) + EMA9 · 5-Minute · Delta Exchange.

Usage:
    python run_supertrend.py                       # default port 5051
    python run_supertrend.py --port 5051
    python run_supertrend.py --leverage 10
    python run_supertrend.py --margin 70

Invariant: live_trading_authorized = False (never changes in this runner).
"""

import argparse
import signal
import sys
import os
import time
import logging

# Load .env file (before config imports)
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

from delta_trading_agent.paper.supertrend_paper_trader import (
    SuperTrendPaperTrader, create_st_paper_config
)
from delta_trading_agent.storage.database import DatabaseManager
from delta_trading_agent.dashboard.app import create_st_app

from logging.handlers import RotatingFileHandler

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(
            "logs/supertrend_paper.log",
            maxBytes=10 * 1024 * 1024,
            backupCount=10,
            encoding="utf-8"
        )
    ]
)
logger = logging.getLogger("STRunner")


def parse_args():
    p = argparse.ArgumentParser(description="SuperTrend BTCUSD Paper Trading Runner")
    p.add_argument("--port", type=int, default=5051, help="Dashboard port (default: 5051)")
    p.add_argument("--host", type=str, default="0.0.0.0", help="Dashboard host (default: 0.0.0.0)")
    p.add_argument("--leverage", type=float, default=10.0, help="Leverage (default: 10)")
    p.add_argument("--margin", type=float, default=30.0, help="Margin allocation %% (default: 30)")
    p.add_argument("--db", type=str, default="delta_trading_st.db", help="SQLite database path")
    p.add_argument("--no-ws", action="store_true", help="Disable WebSocket, use REST polling only")
    return p.parse_args()


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("SuperTrend BTCUSD Paper Trading System")
    logger.info("Strategy: SuperTrend(10,3) + EMA9 Method A · 5m")
    logger.info(f"Leverage: {args.leverage}x  |  Margin: {args.margin}%")
    logger.info(f"Database: {args.db}")
    logger.info(f"Dashboard: http://127.0.0.1:{args.port}/supertrend")
    logger.info("SAFETY: live_trading_authorized = False (paper only)")
    logger.info("=" * 60)

    # Build config
    config = create_st_paper_config(leverage=args.leverage, db_path=args.db)
    config.margin_allocation_pct = args.margin / 100.0
    config.unallocated_cash_pct = 1.0 - config.margin_allocation_pct

    # Hard safety enforcement
    assert config.live_trading_authorized is False, "SAFETY: live_trading_authorized must be False"

    # Build DB and trader
    db = DatabaseManager(args.db)
    trader = SuperTrendPaperTrader(config=config, db=db, use_websocket=not args.no_ws)

    # Graceful shutdown
    def shutdown(sig, frame):
        logger.info("Shutdown signal received. Stopping trader...")
        trader.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Start paper trading engine
    trader.start()

    # Start dashboard
    app = create_st_app(st_trader=trader, db=db)
    logger.info(f"Dashboard running at http://127.0.0.1:{args.port}/supertrend")

    import threading
    flask_thread = threading.Thread(
        target=lambda: app.run(host=args.host, port=args.port, debug=False, use_reloader=False),
        daemon=True,
        name="ST-Dashboard"
    )
    flask_thread.start()

    # Keep main thread alive
    logger.info("Paper trader active. Press Ctrl+C to stop.")
    while True:
        time.sleep(30)
        state = trader.get_state_snapshot()
        acc = state.get("account", {})
        mkt = state.get("market", {})
        pos = state.get("position")
        sigs = state.get("signals_summary", {})
        logger.info(
            f"[Heartbeat] Price=${mkt.get('live_price',0):.2f} | "
            f"Equity=${acc.get('total_equity',0):.2f} | "
            f"DD={acc.get('drawdown_pct',0):.2f}% | "
            f"Position={'NONE' if not pos else pos.get('side','?')} | "
            f"Signals: {sigs.get('generated',0)}G / {sigs.get('accepted',0)}A | "
            f"ST={state.get('market',{}).get('indicators',{}).get('supertrend_direction','?')} | "
            f"CB={'ACTIVE' if acc.get('circuit_breaker_active') else 'OK'}"
        )


if __name__ == "__main__":
    main()
