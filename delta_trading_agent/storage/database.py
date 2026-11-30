"""
Persistent SQLite Database Module.
Stores:
- Candles (OHLCV history)
- Signals generated (with EMA & SuperTrend status and decisions)
- Order executions and trade records
- Account balance and daily PnL snapshots
- System audit logs and circuit breaker events
"""

import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from ..execution.strategy_executor import TradeRecord
from ..signals.signal_generator import TradingSignal


class DatabaseManager:
    def __init__(self, db_path: str = "delta_trading.db"):
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 1. Candles table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS candles (
                timestamp INTEGER PRIMARY KEY,
                symbol TEXT NOT NULL,
                resolution TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 2. Signals table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                signal_type TEXT NOT NULL,
                price REAL NOT NULL,
                supertrend_val REAL NOT NULL,
                supertrend_direction TEXT NOT NULL,
                ema_val REAL NOT NULL,
                ema_slope REAL NOT NULL,
                ema_confirmed INTEGER NOT NULL,
                ema_method TEXT NOT NULL,
                position_at_signal TEXT NOT NULL,
                action TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 3. Trades table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_timestamp INTEGER NOT NULL,
                exit_timestamp INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                contracts INTEGER NOT NULL,
                btc_size REAL NOT NULL,
                margin_used REAL NOT NULL,
                leverage REAL NOT NULL,
                gross_pnl REAL NOT NULL,
                entry_fee REAL NOT NULL,
                exit_fee REAL NOT NULL,
                funding_fee REAL NOT NULL,
                net_pnl REAL NOT NULL,
                return_pct REAL NOT NULL,
                exit_reason TEXT NOT NULL,
                ema_method_used TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 4. Account balance / equity snapshot table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                capital REAL NOT NULL,
                unrealized_pnl REAL NOT NULL,
                total_equity REAL NOT NULL,
                used_margin REAL NOT NULL,
                position_side TEXT NOT NULL,
                position_size REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 5. Audit logs table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                level TEXT NOT NULL,
                module TEXT NOT NULL,
                message TEXT NOT NULL,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 6. Persistent Risk State Table (Survives application restarts)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS risk_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                trading_date TEXT NOT NULL,
                daily_start_capital REAL NOT NULL,
                daily_realized_pnl REAL NOT NULL,
                consecutive_losses INTEGER NOT NULL,
                circuit_breaker_active INTEGER NOT NULL,
                circuit_breaker_reason TEXT NOT NULL,
                peak_equity REAL NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 7. Phase 6 Account State Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS phase6_account_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                current_capital REAL NOT NULL,
                validation_start_ts INTEGER NOT NULL,
                last_processed_4h_ts INTEGER NOT NULL,
                signals_generated INTEGER NOT NULL DEFAULT 0,
                signals_accepted INTEGER NOT NULL DEFAULT 0,
                signals_rejected INTEGER NOT NULL DEFAULT 0,
                missed_entries INTEGER NOT NULL DEFAULT 0,
                total_slippage_usdt REAL NOT NULL DEFAULT 0.0,
                total_spread_usdt REAL NOT NULL DEFAULT 0.0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 8. Phase 6 Active Position Table (Survives restarts)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS phase6_active_position (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                contracts INTEGER NOT NULL,
                btc_size REAL NOT NULL,
                margin_used REAL NOT NULL,
                notional_exposure REAL NOT NULL,
                leverage REAL NOT NULL,
                stop_loss_price REAL NOT NULL,
                trailing_stop_price REAL NOT NULL,
                liquidation_price REAL NOT NULL,
                entry_timestamp INTEGER NOT NULL,
                risk_dollars REAL NOT NULL,
                risk_pct REAL NOT NULL,
                last_funding_ts INTEGER NOT NULL,
                accumulated_funding REAL NOT NULL DEFAULT 0.0,
                entry_fee REAL NOT NULL DEFAULT 0.0,
                entry_slippage REAL NOT NULL DEFAULT 0.0,
                entry_spread REAL NOT NULL DEFAULT 0.0,
                signal_timestamp INTEGER NOT NULL DEFAULT 0,
                fill_timestamp INTEGER NOT NULL DEFAULT 0,
                max_adverse_excursion REAL NOT NULL DEFAULT 0.0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 9. Phase 6 Simulated Orders Ledger
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS phase6_orders (
                order_id TEXT PRIMARY KEY,
                signal_timestamp INTEGER NOT NULL,
                order_timestamp INTEGER NOT NULL,
                fill_timestamp INTEGER NOT NULL,
                candle_timestamp INTEGER NOT NULL,
                side TEXT NOT NULL,
                action TEXT NOT NULL,
                requested_contracts INTEGER NOT NULL,
                filled_contracts INTEGER NOT NULL,
                signal_price REAL NOT NULL,
                best_bid REAL NOT NULL,
                best_ask REAL NOT NULL,
                fill_price REAL NOT NULL,
                execution_delay_ms INTEGER NOT NULL,
                spread_cost_usdt REAL NOT NULL,
                slippage_cost_usdt REAL NOT NULL,
                fee_usdt REAL NOT NULL,
                discrepancy_usdt REAL NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 10. Phase 6 Signals Log
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS phase6_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candle_timestamp INTEGER NOT NULL UNIQUE,
                signal_timestamp INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                close_price REAL NOT NULL,
                volume REAL NOT NULL,
                volume_sma REAL NOT NULL,
                volume_ratio REAL NOT NULL,
                donchian_upper REAL NOT NULL,
                donchian_lower REAL NOT NULL,
                donchian_middle REAL NOT NULL,
                atr REAL NOT NULL,
                action TEXT NOT NULL,
                accepted INTEGER NOT NULL,
                reason TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 11. Phase 6 Completed Trades Ledger
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS phase6_trades (
                trade_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_timestamp INTEGER NOT NULL,
                exit_timestamp INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                contracts INTEGER NOT NULL,
                btc_size REAL NOT NULL,
                margin_used REAL NOT NULL,
                notional_exposure REAL NOT NULL,
                leverage REAL NOT NULL,
                gross_pnl REAL NOT NULL,
                entry_fee REAL NOT NULL,
                exit_fee REAL NOT NULL,
                funding_fee REAL NOT NULL,
                slippage_cost REAL NOT NULL,
                spread_cost REAL NOT NULL,
                net_pnl REAL NOT NULL,
                return_pct REAL NOT NULL,
                exit_reason TEXT NOT NULL,
                risk_dollars REAL NOT NULL,
                risk_pct REAL NOT NULL,
                mae_usdt REAL NOT NULL,
                mae_pct REAL NOT NULL,
                liquidation_price REAL NOT NULL,
                signal_timestamp INTEGER NOT NULL,
                fill_timestamp INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 12. Phase 6 Funding Ledger
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS phase6_funding_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                notional REAL NOT NULL,
                funding_rate REAL NOT NULL,
                funding_fee REAL NOT NULL,
                capital_after REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 13. Phase 6 Daily Reports
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS phase6_daily_reports (
                report_date TEXT PRIMARY KEY,
                starting_equity REAL NOT NULL,
                ending_equity REAL NOT NULL,
                daily_pnl REAL NOT NULL,
                daily_return_pct REAL NOT NULL,
                trades_count INTEGER NOT NULL,
                signals_count INTEGER NOT NULL,
                max_drawdown_pct REAL NOT NULL,
                max_daily_loss_usdt REAL NOT NULL,
                open_unrealized_pnl REAL NOT NULL,
                fees_funding_usdt REAL NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            conn.commit()

    def record_signal(self, symbol: str, signal: TradingSignal):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO signals (
                timestamp, symbol, signal_type, price, supertrend_val,
                supertrend_direction, ema_val, ema_slope, ema_confirmed,
                ema_method, position_at_signal, action, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                signal.timestamp,
                symbol,
                signal.signal_type.value,
                signal.price,
                signal.supertrend_val,
                signal.supertrend_direction,
                signal.ema_val,
                signal.ema_slope,
                1 if signal.ema_confirmed else 0,
                signal.ema_method_used.value,
                signal.position_at_signal.value,
                signal.action,
                signal.reason
            ))
            conn.commit()

    def record_trade(self, trade: TradeRecord):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO trades (
                trade_id, symbol, side, entry_timestamp, exit_timestamp,
                entry_price, exit_price, contracts, btc_size, margin_used,
                leverage, gross_pnl, entry_fee, exit_fee, funding_fee,
                net_pnl, return_pct, exit_reason, ema_method_used
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade.trade_id,
                trade.symbol,
                trade.side.value,
                trade.entry_timestamp,
                trade.exit_timestamp,
                trade.entry_price,
                trade.exit_price,
                trade.contracts,
                trade.btc_size,
                trade.margin_used,
                trade.leverage,
                trade.gross_pnl,
                trade.entry_fee,
                trade.exit_fee,
                trade.funding_fee,
                trade.net_pnl,
                trade.return_pct,
                trade.exit_reason,
                trade.ema_method_used
            ))
            conn.commit()

    def record_equity_snapshot(
        self,
        timestamp: int,
        capital: float,
        unrealized_pnl: float,
        total_equity: float,
        used_margin: float,
        position_side: str,
        position_size: float
    ):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO equity_snapshots (
                timestamp, capital, unrealized_pnl, total_equity,
                used_margin, position_side, position_size
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (timestamp, capital, unrealized_pnl, total_equity, used_margin, position_side, position_size))
            conn.commit()

    def log_event(self, level: str, module: str, message: str, metadata: Optional[Dict[str, Any]] = None):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO audit_logs (level, module, message, metadata)
            VALUES (?, ?, ?, ?)
            """, (level, module, message, json.dumps(metadata or {})))
            conn.commit()

    def get_recent_trades(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trades ORDER BY exit_timestamp DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_recent_signals(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM signals ORDER BY timestamp DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_equity_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM equity_snapshots ORDER BY timestamp ASC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def save_risk_state(
        self,
        trading_date: str,
        daily_start_capital: float,
        daily_realized_pnl: float,
        consecutive_losses: int,
        circuit_breaker_active: bool,
        circuit_breaker_reason: str,
        peak_equity: float
    ):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO risk_state (
                id, trading_date, daily_start_capital, daily_realized_pnl,
                consecutive_losses, circuit_breaker_active, circuit_breaker_reason,
                peak_equity, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                trading_date,
                daily_start_capital,
                daily_realized_pnl,
                consecutive_losses,
                1 if circuit_breaker_active else 0,
                circuit_breaker_reason,
                peak_equity
            ))
            conn.commit()

    def load_risk_state(self) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM risk_state WHERE id = 1")
            row = cursor.fetchone()
            if row:
                d = dict(row)
                d["circuit_breaker_active"] = bool(d["circuit_breaker_active"])
                return d
            return None

    # ── Phase 6 Persistence Methods ────────────────────────────────────────────

    def save_phase6_account_state(
        self,
        current_capital: float,
        validation_start_ts: int,
        last_processed_4h_ts: int,
        signals_generated: int,
        signals_accepted: int,
        signals_rejected: int,
        missed_entries: int,
        total_slippage_usdt: float,
        total_spread_usdt: float
    ):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO phase6_account_state (
                id, current_capital, validation_start_ts, last_processed_4h_ts,
                signals_generated, signals_accepted, signals_rejected, missed_entries,
                total_slippage_usdt, total_spread_usdt, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                current_capital, validation_start_ts, last_processed_4h_ts,
                signals_generated, signals_accepted, signals_rejected, missed_entries,
                total_slippage_usdt, total_spread_usdt
            ))
            conn.commit()

    def load_phase6_account_state(self) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM phase6_account_state WHERE id = 1")
            row = cursor.fetchone()
            return dict(row) if row else None

    def save_phase6_active_position(self, pos: Dict[str, Any]):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO phase6_active_position (
                id, side, entry_price, contracts, btc_size, margin_used,
                notional_exposure, leverage, stop_loss_price, trailing_stop_price,
                liquidation_price, entry_timestamp, risk_dollars, risk_pct,
                last_funding_ts, accumulated_funding, entry_fee, entry_slippage,
                entry_spread, signal_timestamp, fill_timestamp, max_adverse_excursion,
                updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                pos["side"], pos["entry_price"], pos["contracts"], pos["btc_size"],
                pos["margin_used"], pos["notional_exposure"], pos["leverage"],
                pos["stop_loss_price"], pos["trailing_stop_price"], pos["liquidation_price"],
                pos["entry_timestamp"], pos["risk_dollars"], pos["risk_pct"],
                pos["last_funding_ts"], pos.get("accumulated_funding", 0.0),
                pos.get("entry_fee", 0.0), pos.get("entry_slippage", 0.0),
                pos.get("entry_spread", 0.0), pos.get("signal_timestamp", 0),
                pos.get("fill_timestamp", 0), pos.get("max_adverse_excursion", 0.0)
            ))
            conn.commit()

    def load_phase6_active_position(self) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM phase6_active_position WHERE id = 1")
            row = cursor.fetchone()
            return dict(row) if row else None

    def clear_phase6_active_position(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM phase6_active_position WHERE id = 1")
            conn.commit()

    def record_phase6_order(self, order: Dict[str, Any]):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO phase6_orders (
                order_id, signal_timestamp, order_timestamp, fill_timestamp,
                candle_timestamp, side, action, requested_contracts, filled_contracts,
                signal_price, best_bid, best_ask, fill_price, execution_delay_ms,
                spread_cost_usdt, slippage_cost_usdt, fee_usdt, discrepancy_usdt,
                status, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                order["order_id"], order["signal_timestamp"], order["order_timestamp"],
                order["fill_timestamp"], order["candle_timestamp"], order["side"],
                order["action"], order["requested_contracts"], order["filled_contracts"],
                order["signal_price"], order["best_bid"], order["best_ask"],
                order["fill_price"], order["execution_delay_ms"],
                order["spread_cost_usdt"], order["slippage_cost_usdt"],
                order["fee_usdt"], order["discrepancy_usdt"],
                order["status"], order["reason"]
            ))
            conn.commit()

    def has_phase6_signal(self, candle_timestamp: int) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM phase6_signals WHERE candle_timestamp = ?", (candle_timestamp,))
            return cursor.fetchone() is not None

    def record_phase6_signal(self, sig: Dict[str, Any]):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR IGNORE INTO phase6_signals (
                candle_timestamp, signal_timestamp, symbol, close_price,
                volume, volume_sma, volume_ratio, donchian_upper,
                donchian_lower, donchian_middle, atr, action, accepted, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                sig["candle_timestamp"], sig["signal_timestamp"], sig["symbol"],
                sig["close_price"], sig["volume"], sig["volume_sma"], sig["volume_ratio"],
                sig["donchian_upper"], sig["donchian_lower"], sig["donchian_middle"],
                sig["atr"], sig["action"], 1 if sig["accepted"] else 0, sig["reason"]
            ))
            conn.commit()

    def record_phase6_trade(self, trade: Dict[str, Any]):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO phase6_trades (
                trade_id, symbol, side, entry_timestamp, exit_timestamp,
                entry_price, exit_price, contracts, btc_size, margin_used,
                notional_exposure, leverage, gross_pnl, entry_fee, exit_fee,
                funding_fee, slippage_cost, spread_cost, net_pnl, return_pct,
                exit_reason, risk_dollars, risk_pct, mae_usdt, mae_pct,
                liquidation_price, signal_timestamp, fill_timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade["trade_id"], trade["symbol"], trade["side"],
                trade["entry_timestamp"], trade["exit_timestamp"],
                trade["entry_price"], trade["exit_price"], trade["contracts"],
                trade["btc_size"], trade["margin_used"], trade["notional_exposure"],
                trade["leverage"], trade["gross_pnl"], trade["entry_fee"],
                trade["exit_fee"], trade["funding_fee"], trade["slippage_cost"],
                trade["spread_cost"], trade["net_pnl"], trade["return_pct"],
                trade["exit_reason"], trade["risk_dollars"], trade["risk_pct"],
                trade["mae_usdt"], trade["mae_pct"], trade["liquidation_price"],
                trade["signal_timestamp"], trade["fill_timestamp"]
            ))
            conn.commit()

    def record_phase6_funding(self, entry: Dict[str, Any]):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO phase6_funding_ledger (
                timestamp, symbol, side, notional, funding_rate, funding_fee, capital_after
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                entry["timestamp"], entry["symbol"], entry["side"],
                entry["notional"], entry["funding_rate"],
                entry["funding_fee"], entry["capital_after"]
            ))
            conn.commit()

    def save_phase6_daily_report(self, report: Dict[str, Any]):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO phase6_daily_reports (
                report_date, starting_equity, ending_equity, daily_pnl,
                daily_return_pct, trades_count, signals_count, max_drawdown_pct,
                max_daily_loss_usdt, open_unrealized_pnl, fees_funding_usdt, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                report["report_date"], report["starting_equity"], report["ending_equity"],
                report["daily_pnl"], report["daily_return_pct"], report["trades_count"],
                report["signals_count"], report["max_drawdown_pct"],
                report["max_daily_loss_usdt"], report["open_unrealized_pnl"],
                report["fees_funding_usdt"]
            ))
            conn.commit()

    def get_phase6_trades(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM phase6_trades ORDER BY exit_timestamp DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_phase6_orders(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM phase6_orders ORDER BY order_timestamp DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_phase6_signals(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM phase6_signals ORDER BY candle_timestamp DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_phase6_funding_ledger(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM phase6_funding_ledger ORDER BY timestamp DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_phase6_daily_reports(self, limit: int = 120) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM phase6_daily_reports ORDER BY report_date DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    # ── SuperTrend Strategy Persistence Methods ─────────────────────────────────

    def _init_st_tables(self):
        """Create SuperTrend strategy tables if not present."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS st_account_state (
                id INTEGER PRIMARY KEY DEFAULT 1,
                current_capital REAL NOT NULL,
                paper_start_ts INTEGER NOT NULL,
                last_processed_5m_ts INTEGER NOT NULL DEFAULT 0,
                signals_generated INTEGER NOT NULL DEFAULT 0,
                signals_accepted INTEGER NOT NULL DEFAULT 0,
                signals_rejected INTEGER NOT NULL DEFAULT 0,
                missed_entries INTEGER NOT NULL DEFAULT 0,
                total_slippage_usdt REAL NOT NULL DEFAULT 0,
                total_spread_usdt REAL NOT NULL DEFAULT 0,
                consecutive_losses INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )""")
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS st_active_position (
                id INTEGER PRIMARY KEY DEFAULT 1,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                contracts INTEGER NOT NULL,
                btc_size REAL NOT NULL,
                margin_used REAL NOT NULL,
                notional_exposure REAL NOT NULL,
                leverage REAL NOT NULL,
                liquidation_price REAL NOT NULL,
                entry_timestamp INTEGER NOT NULL,
                last_funding_ts INTEGER NOT NULL,
                accumulated_funding REAL NOT NULL DEFAULT 0,
                entry_fee REAL NOT NULL DEFAULT 0,
                entry_slippage REAL NOT NULL DEFAULT 0,
                entry_spread REAL NOT NULL DEFAULT 0,
                signal_timestamp INTEGER NOT NULL DEFAULT 0,
                fill_timestamp INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )""")
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS st_orders (
                order_id TEXT PRIMARY KEY,
                signal_timestamp INTEGER,
                order_timestamp INTEGER,
                fill_timestamp INTEGER,
                candle_timestamp INTEGER,
                side TEXT,
                action TEXT,
                requested_contracts INTEGER,
                filled_contracts INTEGER,
                signal_price REAL,
                best_bid REAL,
                best_ask REAL,
                fill_price REAL,
                execution_delay_ms INTEGER,
                spread_cost_usdt REAL,
                slippage_cost_usdt REAL,
                fee_usdt REAL,
                discrepancy_usdt REAL,
                status TEXT,
                reason TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )""")
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS st_trades (
                trade_id TEXT PRIMARY KEY,
                symbol TEXT,
                side TEXT,
                entry_timestamp INTEGER,
                exit_timestamp INTEGER,
                entry_price REAL,
                exit_price REAL,
                contracts INTEGER,
                btc_size REAL,
                margin_used REAL,
                notional_exposure REAL,
                leverage REAL,
                gross_pnl REAL,
                entry_fee REAL,
                exit_fee REAL,
                funding_fee REAL,
                slippage_cost REAL,
                spread_cost REAL,
                net_pnl REAL,
                return_pct REAL,
                exit_reason TEXT,
                liquidation_price REAL,
                signal_timestamp INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )""")
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS st_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candle_ts INTEGER UNIQUE,
                signal_type TEXT,
                action TEXT,
                price REAL,
                supertrend REAL,
                supertrend_direction TEXT,
                ema9 REAL,
                ema_confirmed INTEGER,
                reason TEXT,
                result TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )""")

    def save_st_account_state(self, state: Dict[str, Any]):
        self._init_st_tables()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO st_account_state (
                id, current_capital, paper_start_ts, last_processed_5m_ts,
                signals_generated, signals_accepted, signals_rejected, missed_entries,
                total_slippage_usdt, total_spread_usdt, consecutive_losses, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                state["current_capital"], state["paper_start_ts"], state["last_processed_5m_ts"],
                state["signals_generated"], state["signals_accepted"], state["signals_rejected"],
                state["missed_entries"], state["total_slippage_usdt"], state["total_spread_usdt"],
                state["consecutive_losses"]
            ))

    def load_st_account_state(self) -> Optional[Dict[str, Any]]:
        try:
            self._init_st_tables()
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM st_account_state WHERE id = 1")
                row = cursor.fetchone()
                return dict(row) if row else None
        except Exception:
            return None

    def save_st_active_position(self, pos: Dict[str, Any]):
        self._init_st_tables()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO st_active_position (
                id, side, entry_price, contracts, btc_size, margin_used,
                notional_exposure, leverage, liquidation_price, entry_timestamp,
                last_funding_ts, accumulated_funding, entry_fee, entry_slippage,
                entry_spread, signal_timestamp, fill_timestamp, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                pos["side"], pos["entry_price"], pos["contracts"], pos["btc_size"],
                pos["margin_used"], pos["notional_exposure"], pos["leverage"],
                pos["liquidation_price"], pos["entry_timestamp"],
                pos["last_funding_ts"], pos.get("accumulated_funding", 0.0),
                pos.get("entry_fee", 0.0), pos.get("entry_slippage", 0.0),
                pos.get("entry_spread", 0.0), pos.get("signal_timestamp", 0),
                pos.get("fill_timestamp", 0)
            ))

    def load_st_active_position(self) -> Optional[Dict[str, Any]]:
        try:
            self._init_st_tables()
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM st_active_position WHERE id = 1")
                row = cursor.fetchone()
                return dict(row) if row else None
        except Exception:
            return None

    def clear_st_active_position(self):
        self._init_st_tables()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM st_active_position WHERE id = 1")

    def record_st_order(self, order: Dict[str, Any]):
        self._init_st_tables()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR IGNORE INTO st_orders (
                order_id, signal_timestamp, order_timestamp, fill_timestamp,
                candle_timestamp, side, action, requested_contracts, filled_contracts,
                signal_price, best_bid, best_ask, fill_price, execution_delay_ms,
                spread_cost_usdt, slippage_cost_usdt, fee_usdt, discrepancy_usdt, status, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                order["order_id"], order["signal_timestamp"], order["order_timestamp"],
                order["fill_timestamp"], order["candle_timestamp"], order["side"],
                order["action"], order["requested_contracts"], order["filled_contracts"],
                order["signal_price"], order["best_bid"], order["best_ask"],
                order["fill_price"], order["execution_delay_ms"],
                order["spread_cost_usdt"], order["slippage_cost_usdt"],
                order["fee_usdt"], order["discrepancy_usdt"], order["status"], order["reason"]
            ))

    def record_st_trade(self, trade: Dict[str, Any]):
        self._init_st_tables()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR IGNORE INTO st_trades (
                trade_id, symbol, side, entry_timestamp, exit_timestamp,
                entry_price, exit_price, contracts, btc_size, margin_used,
                notional_exposure, leverage, gross_pnl, entry_fee, exit_fee,
                funding_fee, slippage_cost, spread_cost, net_pnl, return_pct,
                exit_reason, liquidation_price, signal_timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade["trade_id"], trade["symbol"], trade["side"],
                trade["entry_timestamp"], trade["exit_timestamp"],
                trade["entry_price"], trade["exit_price"], trade["contracts"],
                trade["btc_size"], trade["margin_used"], trade["notional_exposure"],
                trade["leverage"], trade["gross_pnl"], trade["entry_fee"],
                trade["exit_fee"], trade["funding_fee"], trade["slippage_cost"],
                trade["spread_cost"], trade["net_pnl"], trade["return_pct"],
                trade["exit_reason"], trade["liquidation_price"], trade["signal_timestamp"]
            ))

    def record_st_signal(self, sig: Dict[str, Any]):
        self._init_st_tables()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR IGNORE INTO st_signals (
                candle_ts, signal_type, action, price, supertrend,
                supertrend_direction, ema9, ema_confirmed, reason, result
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                sig["candle_ts"], sig["signal_type"], sig["action"], sig["price"],
                sig.get("supertrend", 0), sig.get("supertrend_direction", ""),
                sig.get("ema9", 0), 1 if sig.get("ema_confirmed") else 0,
                sig["reason"], sig.get("result", "")
            ))

    def get_st_trades(self, limit: int = 200) -> List[Dict[str, Any]]:
        try:
            self._init_st_tables()
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM st_trades ORDER BY exit_timestamp DESC LIMIT ?", (limit,))
                return [dict(row) for row in cursor.fetchall()]
        except Exception:
            return []

    def get_st_orders(self, limit: int = 100) -> List[Dict[str, Any]]:
        try:
            self._init_st_tables()
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM st_orders ORDER BY order_timestamp DESC LIMIT ?", (limit,))
                return [dict(row) for row in cursor.fetchall()]
        except Exception:
            return []

    def get_st_signals(self, limit: int = 100) -> List[Dict[str, Any]]:
        try:
            self._init_st_tables()
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM st_signals ORDER BY candle_ts DESC LIMIT ?", (limit,))
                return [dict(row) for row in cursor.fetchall()]
        except Exception:
            return []
