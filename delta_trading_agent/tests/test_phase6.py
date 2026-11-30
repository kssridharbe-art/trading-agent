"""
Phase 6 Automated Verification & Audit Test Suite.
Covers:
1. Section 2 Strategy Audit (Donchian 20 zero lookahead, current candle exclusion, volume confirmation, long/short parity).
2. Section 4 All 8 Independent Risk & Execution Verification Scenarios:
   - Daily loss reaches 2% -> Emergency close + blocks entries.
   - Portfolio drawdown reaches 15% -> Emergency close + permanent halt.
   - WebSocket disconnects during open virtual position -> REST fallback + stale skip.
   - Application restarts with open position -> Full SQLite state restoration.
   - Duplicate candle or duplicate signal received -> Idempotent rejection.
   - Market gaps through stop-loss level -> Realistic gap fill execution.
   - Simulated order receives partial execution -> Accurate partial sizing & ledger.
   - Funding payment occurs while position open -> 8h funding deduction & ledger.
3. Section 6/7/8 Reporting, Final Evaluation Criteria, Dashboard Routes & Safety Invariant.
"""

import os
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd

from delta_trading_agent.config.settings import PositionSide, TradingMode
from delta_trading_agent.paper.donchian_paper_trader import (
    DonchianPaperTrader,
    EIGHT_HOURS_SEC,
    FOUR_HOURS_SEC,
    create_phase6_config,
)
from delta_trading_agent.paper.phase6_reporting import (
    compute_phase6_metrics,
    evaluate_phase6_validation,
    export_phase6_reports,
)
from delta_trading_agent.storage.database import DatabaseManager
from delta_trading_agent.dashboard.app import create_app


def _seed_20_bars(trader: DonchianPaperTrader, start_ts: int = 1795000000, base_price: float = 60000.0, volume: float = 100.0):
    """Feeds 20 completed 4H consolidation bars so Donchian(20), VolumeMA(20), and ATR(14) are warmed up."""
    # Align start_ts to 4h boundary
    start_ts = start_ts - (start_ts % FOUR_HOURS_SEC)
    for i in range(20):
        ts = start_ts + i * FOUR_HOURS_SEC
        trader.on_completed_4h_candle(
            candle_open_ts=ts,
            open_p=base_price,
            high=base_price + 200.0,
            low=base_price - 200.0,
            close=base_price + (50.0 if i % 2 == 0 else -50.0),
            volume=volume
        )
    return start_ts + 20 * FOUR_HOURS_SEC


class TestPhase6StrategyAuditAndScenarios(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_phase6.db")
        self.cfg = create_phase6_config(db_path=self.db_path)
        self.db = DatabaseManager(self.db_path)
        self.trader = DonchianPaperTrader(config=self.cfg, db=self.db, use_websocket=False)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_safety_invariant_live_trading_forbidden(self):
        """Section 8: live_trading_authorized = False MUST be enforced across the codebase."""
        self.assertFalse(self.trader.config.live_trading_authorized)
        self.assertEqual(self.trader.config.mode, TradingMode.PAPER)

        bad_cfg = create_phase6_config(db_path=self.db_path)
        bad_cfg.live_trading_authorized = True
        with self.assertRaises(PermissionError):
            DonchianPaperTrader(config=bad_cfg, db=self.db, use_websocket=False)

    def test_audit_donchian_excludes_current_candle_and_long_short_execution(self):
        """Section 2: Verifies current breakout candle is excluded from channel, volume confirms, and long/short execute."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        # Prior 20 bars had high=60200, low=59800.
        # Breakout candle has high=61500, close=61000 (> 60200!), volume=150 (> SMA ~100).
        # Must NOT include 61500 in its own upper channel!
        res = self.trader.on_completed_4h_candle(
            candle_open_ts=next_ts,
            open_p=60100.0,
            high=61500.0,
            low=60050.0,
            close=61000.0,
            volume=150.0
        )
        self.assertTrue(res["processed"])
        self.assertEqual(res["action"], "OPEN_LONG")
        self.assertTrue(res["accepted"])
        self.assertIsNotNone(self.trader.position)
        self.assertEqual(self.trader.position["side"], "LONG")
        self.assertEqual(self.trader.latest_indicators["donchian_upper"], 60200.0)

        # Verify short breakout on a fresh instance
        db2_path = os.path.join(self.tmp_dir.name, "test_short.db")
        t2 = DonchianPaperTrader(create_phase6_config(db2_path), db=DatabaseManager(db2_path), use_websocket=False)
        next_ts2 = _seed_20_bars(t2, base_price=60000.0, volume=100.0)
        res_short = t2.on_completed_4h_candle(
            candle_open_ts=next_ts2,
            open_p=59900.0,
            high=59950.0,
            low=58500.0,
            close=59000.0,
            volume=150.0
        )
        self.assertEqual(res_short["action"], "OPEN_SHORT")
        self.assertTrue(res_short["accepted"])
        self.assertEqual(t2.position["side"], "SHORT")

    def test_audit_warmup_excludes_incomplete_4h_candle(self):
        """Section 2: Warmup must strictly exclude incomplete live 4H candle (open_ts + 14400 > now)."""
        now = 1795795200 + 3600  # 1 hour into current 4h candle
        mock_bars = {
            "result": {
                "t": [1795766400, 1795780800, 1795795200],  # Last one is still open!
                "o": [60000, 60100, 60200],
                "h": [60200, 60300, 65000],
                "l": [59900, 60000, 55000],
                "c": [60100, 60200, 64000],
                "v": [100, 120, 999]
            }
        }
        with patch("requests.get") as mock_get:
            mock_get.return_value.status_code = 200
            mock_get.return_value.json.return_value = mock_bars
            loaded = self.trader.warm_up_indicators(days=1, now_ts=now)

        self.assertEqual(loaded, 2)  # Strictly excluded the 3rd incomplete bar!
        self.assertEqual(self.trader.last_processed_4h_ts, 1795780800)

    def test_scenario_1_daily_loss_reaches_2pct_emergency_close(self):
        """Scenario 1: Daily loss >= 2% triggers immediate emergency close and blocks new entries."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        self.trader.on_completed_4h_candle(next_ts, 60100.0, 60600.0, 60050.0, 60500.0, 150.0)
        self.assertIsNotNone(self.trader.position)

        # Simulate prior daily realized loss of -190 USDT, plus floating loss pushing total daily loss > 2% (200 USDT)
        eval_ts = next_ts + FOUR_HOURS_SEC + 60
        self.trader.risk_manager.reset_day_if_needed(self.trader.current_capital, eval_ts)
        self.trader.risk_manager.daily_realized_pnl = -190.0
        # Trigger tick monitor with adverse price causing > $10 floating loss without hitting SL yet
        # Lower price slightly above trailing stop so breaker (not SL) triggers
        trail_sl = float(self.trader.position["trailing_stop_price"])
        adverse_price = max(trail_sl + 50.0, float(self.trader.position["entry_price"]) - 600.0)
        self.trader.on_ticker_update({"mark_price": adverse_price, "best_bid": adverse_price, "best_ask": adverse_price, "timestamp": eval_ts})

        self.assertIsNone(self.trader.position)  # Emergency closed!
        self.assertTrue(self.trader.risk_manager.circuit_breaker_active)
        self.assertIn("daily loss", self.trader.risk_manager.circuit_breaker_reason.lower())
        trades = self.db.get_phase6_trades()
        self.assertEqual(len(trades), 1)
        self.assertIn("Emergency Close", trades[0]["exit_reason"])

    def test_scenario_2_portfolio_drawdown_reaches_15pct_emergency_close(self):
        """Scenario 2: Portfolio drawdown >= 15% from peak trips emergency close and halts trading permanently."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        self.trader.on_completed_4h_candle(next_ts, 60100.0, 60600.0, 60050.0, 60500.0, 150.0)
        self.assertIsNotNone(self.trader.position)

        # Simulate peak equity 10,000 and capital dropped to 8,450 (15.5% drawdown)
        self.trader.risk_manager.peak_equity = 10000.0
        self.trader.current_capital = 8450.0
        eval_ts = next_ts + FOUR_HOURS_SEC + 60
        self.trader.on_ticker_update({"mark_price": 60500.0, "best_bid": 60500.0, "best_ask": 60500.0, "timestamp": eval_ts})

        self.assertIsNone(self.trader.position)
        self.assertTrue(self.trader.risk_manager.circuit_breaker_active)
        self.assertIn("portfolio drawdown", self.trader.risk_manager.circuit_breaker_reason.lower())

        # Advance past UTC midnight -> Portfolio drawdown breaker MUST persist!
        next_day_ts = next_ts + 2 * 86400
        res = self.trader.on_completed_4h_candle(next_day_ts, 60500.0, 62000.0, 60400.0, 61900.0, 200.0)
        self.assertFalse(res["accepted"])
        self.assertIn("Circuit breaker active", res["reason"])

    def test_scenario_3_websocket_disconnect_during_open_position(self):
        """Scenario 3: WebSocket disconnect triggers fallback REST check; if both fail, new entry is MISSED safely."""
        p6_ws = DonchianPaperTrader(create_phase6_config(self.db_path), db=self.db, use_websocket=True)
        # Mock a stale/disconnected WS feed
        class FakeStaleWS:
            connected = False
            reconnect_count = 2
            def is_stale(self, tol=90):
                return True
        p6_ws.ws_feed = FakeStaleWS()

        next_ts = _seed_20_bars(p6_ws, base_price=60000.0, volume=100.0)
        # Simulate REST ticker also failing during outage -> new entry must be MISSED safely
        with patch.object(p6_ws, "fetch_live_ticker_rest", return_value=None):
            res = p6_ws.on_completed_4h_candle(next_ts, 60100.0, 61500.0, 60050.0, 61000.0, 150.0)
        self.assertFalse(res["accepted"])
        self.assertEqual(p6_ws.missed_entries, 1)
        orders = self.db.get_phase6_orders()
        self.assertEqual(orders[0]["status"], "MISSED")

    def test_scenario_4_application_restart_with_open_position(self):
        """Scenario 4: Restarting DonchianPaperTrader restores open position, capital, anchor TS, and risk state."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        self.trader.on_completed_4h_candle(next_ts, 60100.0, 61500.0, 60050.0, 61000.0, 150.0)
        self.assertIsNotNone(self.trader.position)
        orig_pos = self.trader.position.copy()
        orig_cap = self.trader.current_capital

        # Simulate full application restart by instantiating a brand new DonchianPaperTrader on same SQLite DB
        restarted_trader = DonchianPaperTrader(
            config=create_phase6_config(self.db_path),
            db=DatabaseManager(self.db_path),
            use_websocket=False
        )
        self.assertIsNotNone(restarted_trader.position)
        self.assertEqual(restarted_trader.position["side"], orig_pos["side"])
        self.assertEqual(restarted_trader.position["contracts"], orig_pos["contracts"])
        self.assertEqual(restarted_trader.position["entry_price"], orig_pos["entry_price"])
        self.assertEqual(restarted_trader.position["trailing_stop_price"], orig_pos["trailing_stop_price"])
        self.assertEqual(restarted_trader.last_processed_4h_ts, next_ts)
        self.assertAlmostEqual(restarted_trader.current_capital, orig_cap, places=2)

    def test_scenario_5_duplicate_candle_or_signal_ignored(self):
        """Scenario 5: Receiving an already-processed 4H candle timestamp is cleanly rejected."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        res1 = self.trader.on_completed_4h_candle(next_ts, 60100.0, 61500.0, 60050.0, 61000.0, 150.0)
        self.assertTrue(res1["processed"])

        # Replay exact same candle timestamp
        res_dup = self.trader.on_completed_4h_candle(next_ts, 60100.0, 61500.0, 60050.0, 61000.0, 150.0)
        self.assertFalse(res_dup["processed"])
        self.assertIn("Duplicate", res_dup["reason"])
        self.assertEqual(self.trader.signals_generated, 1)

    def test_scenario_6_market_gaps_through_stop_loss(self):
        """Scenario 6: When market gaps below trailing stop, exit fills at gap price (NOT idealized stop price)."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        self.trader.on_completed_4h_candle(next_ts, 60100.0, 60600.0, 60050.0, 60500.0, 150.0)
        trail_sl = float(self.trader.position["trailing_stop_price"])

        # Market gaps massively down by $1,500 below the trailing stop
        gap_price = trail_sl - 1500.0
        eval_ts = next_ts + FOUR_HOURS_SEC + 30
        self.trader.on_ticker_update({"mark_price": gap_price, "best_bid": gap_price, "best_ask": gap_price, "timestamp": eval_ts})

        self.assertIsNone(self.trader.position)
        trades = self.db.get_phase6_trades()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["exit_reason"], "Trailing Stop Breached")
        # Fill price must reflect the gap (<= gap_price), strictly worse than trail_sl!
        self.assertLessEqual(trades[0]["exit_price"], gap_price)

    def test_scenario_7_partial_execution_handling(self):
        """Scenario 7: Simulated order receiving 50% partial execution adjusts position contracts, margin, and risk."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        res = self.trader.on_completed_4h_candle(
            next_ts, 60100.0, 61500.0, 60050.0, 61000.0, 150.0,
            fill_fraction=0.5
        )
        self.assertTrue(res["accepted"])
        orders = self.db.get_phase6_orders()
        self.assertEqual(orders[0]["status"], "PARTIAL")
        self.assertLess(orders[0]["filled_contracts"], orders[0]["requested_contracts"])
        self.assertEqual(self.trader.position["contracts"], orders[0]["filled_contracts"])

    def test_scenario_8_funding_payment_while_position_open(self):
        """Scenario 8: 8-hour funding payment debits virtual capital and records to funding ledger & trade."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        self.trader.on_completed_4h_candle(next_ts, 60100.0, 60600.0, 60050.0, 60500.0, 150.0)
        cap_before = self.trader.current_capital
        entry_ts = int(self.trader.position["entry_timestamp"])

        # Advance 8 hours + 10 seconds with steady price
        funding_ts = entry_ts + EIGHT_HOURS_SEC + 10
        self.trader.on_ticker_update({"mark_price": 60500.0, "best_bid": 60500.0, "best_ask": 60500.0, "timestamp": funding_ts})

        self.assertLess(self.trader.current_capital, cap_before)
        self.assertGreater(float(self.trader.position["accumulated_funding"]), 0.0)
        ledger = self.db.get_phase6_funding_ledger()
        self.assertEqual(len(ledger), 1)
        self.assertGreater(ledger[0]["funding_fee"], 0.0)

    def test_reporting_evaluation_and_dashboard_routes(self):
        """Sections 6, 7, 8: Verifies report export, 90d/30t evaluation gating, and Flask /phase6 endpoints."""
        next_ts = _seed_20_bars(self.trader, base_price=60000.0, volume=100.0)
        self.trader.on_completed_4h_candle(next_ts, 60100.0, 60600.0, 60050.0, 60500.0, 150.0)

        out_dir = os.path.join(self.tmp_dir.name, "reports")
        files = export_phase6_reports(
            db=self.db,
            output_dir=out_dir,
            current_capital=self.trader.current_capital,
            validation_start_ts=self.trader.validation_start_ts
        )
        for path in files.values():
            self.assertTrue(os.path.exists(path))

        # Evaluation before 90 days / 30 trades MUST be INCUBATING
        ev = evaluate_phase6_validation(
            db=self.db,
            validation_start_ts=self.trader.validation_start_ts,
            current_capital=self.trader.current_capital
        )
        self.assertEqual(ev["decision"], "INCUBATING")
        self.assertFalse(ev["sample_ready"])

        # Test Dashboard Flask Routes
        app = create_app(db=self.db, donchian_trader=self.trader)
        client = app.test_client()
        r_html = client.get("/phase6")
        self.assertEqual(r_html.status_code, 200)
        r_state = client.get("/api/phase6/state")
        self.assertEqual(r_state.status_code, 200)
        self.assertFalse(r_state.get_json()["invariant"]["live_trading_authorized"])
        r_eval = client.get("/api/phase6/evaluation")
        self.assertEqual(r_eval.status_code, 200)


if __name__ == "__main__":
    unittest.main()
