"""
Phase 6 Runner: Donchian 20 (4H) Live-Market Paper Validation & Dashboard Server.
Connects strictly to Delta Exchange public market-data feeds (REST + WebSocket).
Invariant: live_trading_authorized = False (strictly enforced).
"""

import argparse
import signal
import sys
import time
import logging
import os

# Load .env file if present (before any config imports)
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

from delta_trading_agent.paper.donchian_paper_trader import DonchianPaperTrader, create_phase6_config
from delta_trading_agent.paper.phase6_reporting import export_phase6_reports
from delta_trading_agent.storage.database import DatabaseManager
from delta_trading_agent.dashboard.app import create_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)


def main():
    parser = argparse.ArgumentParser(description="Phase 6: 4H Donchian 20 Live-Market Paper Validation")
    parser.add_argument("--port", type=int, default=5050, help="Dashboard web port (default: 5050)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host bind address (default: 127.0.0.1)")
    parser.add_argument("--db", type=str, default="delta_trading_phase6.db", help="SQLite DB path")
    parser.add_argument("--no-dashboard", action="store_true", help="Run CLI paper trader without web dashboard")
    parser.add_argument("--no-ws", action="store_true", help="Disable WebSocket and use REST polling only")
    args = parser.parse_args()

    cfg = create_phase6_config(db_path=args.db)
    assert cfg.live_trading_authorized is False, "SAFETY INVARIANT: live_trading_authorized MUST be False"

    db = DatabaseManager(cfg.db_path)
    p6_trader = DonchianPaperTrader(config=cfg, db=db, use_websocket=(not args.no_ws))

    print("=" * 72)
    print("PHASE 6: DONCHIAN 20 (4H) LIVE-MARKET PAPER VALIDATION")
    print("=" * 72)
    print(f"Instrument:           {cfg.symbol} Perpetual")
    print(f"Signal Timeframe:     4H (completed bars only, zero lookahead)")
    print(f"Donchian / Vol / ATR: 20-period / Vol>SMA20 / ATR(14)*2.0")
    print(f"Virtual Capital:      {cfg.initial_capital:,.2f} USDT")
    print(f"Margin / Leverage:    10% Max Margin | 5x Leverage (50% Max Notional)")
    print(f"Risk Per Trade Cap:   0.5% Equity | Daily Breaker: 2% | Portfolio DD: 15%")
    print(f"Live Trading Flag:    live_trading_authorized = {cfg.live_trading_authorized}")
    print(f"Database:             {cfg.db_path}")
    if not args.no_dashboard:
        print(f"Dashboard URL:        http://{args.host}:{args.port}/phase6")
    print("=" * 72)

    p6_trader.start()

    def handle_exit(sig, frame):
        print("\nStopping Phase 6 Paper Validation & Exporting Reports...")
        p6_trader.stop()
        export_phase6_reports(
            db=db,
            current_capital=p6_trader.current_capital,
            unrealized_pnl=p6_trader._calculate_unrealized_pnl(p6_trader.live_price),
            peak_equity=p6_trader.risk_manager.peak_equity,
            validation_start_ts=p6_trader.validation_start_ts
        )
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_exit)

    if not args.no_dashboard:
        app = create_app(db=db, donchian_trader=p6_trader)
        app.run(host=args.host, port=args.port, debug=False)
    else:
        try:
            while True:
                time.sleep(30)
                st = p6_trader.get_validation_status()
                acc = st["account"]
                mkt = st["market"]
                ind = mkt.get("indicators", {})
                prog = st["validation_progress"]
                print(
                    f"[P6 STATUS] Price={mkt['live_price']:.2f} | Donch=[{ind.get('donchian_lower')}, {ind.get('donchian_upper')}] "
                    f"| Equity={acc['total_equity']:.2f} | DD={acc['drawdown_pct']:.2f}% "
                    f"| Days={prog['days_elapsed']}/90 | Trades={prog['completed_trades']}/30"
                )
        except KeyboardInterrupt:
            handle_exit(None, None)


if __name__ == "__main__":
    main()
