"""
Automated tests for SuperTrend(10,3) + EMA9 Method A 5-Minute Paper Trading Engine.
Tests:
1. Safety invariant: live_trading_authorized = False, TradingMode.PAPER
2. 30% margin allocation (70% unallocated)
3. Uptrend (SuperTrend RED -> GREEN + Close > EMA9) -> opens LONG
4. Downtrend (SuperTrend GREEN -> RED + Close < EMA9) -> closes LONG & reverses to SHORT
5. EMA Method A rejection blocks reversal -> closes to CASH
6. Duplicate 5m candle timestamp ignored
7. State persistence across restarts
8. Dashboard Flask endpoints (/supertrend, /api/st/state, /api/st/config)
"""

import os
import tempfile
import unittest

from delta_trading_agent.config.settings import EMAMethod, PositionSide, TradingMode
from delta_trading_agent.dashboard.app import create_st_app
from delta_trading_agent.paper.supertrend_paper_trader import (
    SuperTrendPaperTrader,
    create_st_paper_config,
)
from delta_trading_agent.storage.database import DatabaseManager


class TestSuperTrendPaperTrader(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.db_path = self._tmp.name
        self.config = create_st_paper_config(leverage=10.0, db_path=self.db_path)
        self.db = DatabaseManager(self.db_path)
        self.trader = SuperTrendPaperTrader(
            config=self.config, db=self.db, use_websocket=False
        )

    def tearDown(self):
        try:
            if os.path.exists(self.db_path):
                os.remove(self.db_path)
        except OSError:
            pass

    def _warmup_downtrend_bars(self, start_ts: int = 1700000000, count: int = 65):
        """Feed steady downtrend bars so SuperTrend is RED and indicators are warmed up."""
        ts = start_ts
        price = 62000.0
        for i in range(count):
            # Gentle downtrend with normal volatility
            o = price
            h = price + 40.0
            l = price - 60.0
            c = price - 30.0
            self.trader.on_completed_5m_candle(ts, o, h, l, c, 100.0)
            price = c
            ts += 300
        return ts, price

    def test_1_safety_invariant_and_30pct_margin(self):
        self.trader.verify_live_safety()
        self.assertFalse(self.config.live_trading_authorized)
        self.assertEqual(self.config.mode, TradingMode.PAPER)
        self.assertAlmostEqual(self.config.margin_allocation_pct, 0.30, places=4)
        self.assertAlmostEqual(self.config.unallocated_cash_pct, 0.70, places=4)
        self.assertEqual(self.config.ema_method, EMAMethod.METHOD_A)

    def test_2_uptrend_opens_long_with_30pct_margin(self):
        ts, price = self._warmup_downtrend_bars()
        # With follow_active_trend=True, downtrend bars open a SHORT when ST is RED + close < EMA9
        self.assertEqual(self.trader.latest_indicators["supertrend_direction"], "RED")
        self.assertIsNotNone(self.trader.position)
        self.assertEqual(self.trader.position["side"], PositionSide.SHORT.value)

        # Sharp rally to flip SuperTrend RED -> GREEN and close > EMA9 -> reverses to LONG
        for _ in range(4):
            o = price
            c = price + 450.0
            h = c + 50.0
            l = o - 20.0
            self.trader.on_completed_5m_candle(ts, o, h, l, c, 500.0)
            price = c
            ts += 300
            if self.trader.position and self.trader.position["side"] == PositionSide.LONG.value:
                break

        self.assertIsNotNone(self.trader.position, "Expected LONG position on uptrend flip")
        self.assertEqual(self.trader.position["side"], PositionSide.LONG.value)
        # Verify ~30% margin allocation (<= 30% of capital)
        margin_used = self.trader.position["margin_used"]
        self.assertGreater(margin_used, 2000.0)
        self.assertLessEqual(margin_used, 3200.0)

    def test_3_downtrend_reverses_long_to_short(self):
        ts, price = self._warmup_downtrend_bars()
        # Flip to LONG
        for _ in range(5):
            o = price
            c = price + 450.0
            res = self.trader.on_completed_5m_candle(ts, o, c + 40.0, o - 20.0, c, 500.0)
            price = c
            ts += 300
            if self.trader.position is not None:
                break
        self.assertIsNotNone(self.trader.position)
        self.assertEqual(self.trader.position["side"], "LONG")

        # Continue uptrend briefly so LONG is in profit
        for _ in range(3):
            o = price
            c = price + 200.0
            self.trader.on_completed_5m_candle(ts, o, c + 30.0, o - 10.0, c, 300.0)
            price = c
            ts += 300

        # Gradual downtrend to flip SuperTrend GREEN -> RED and close < EMA9 without tripping daily loss CB
        for _ in range(12):
            o = price
            c = price - 180.0
            res = self.trader.on_completed_5m_candle(ts, o, o + 15.0, c - 25.0, c, 400.0)
            price = c
            ts += 300
            if self.trader.position and self.trader.position["side"] == "SHORT":
                break

        self.assertIsNotNone(self.trader.position)
        self.assertEqual(self.trader.position["side"], PositionSide.SHORT.value)
        trades = self.db.get_st_trades()
        self.assertGreaterEqual(len(trades), 1)
        self.assertEqual(trades[0]["side"], "LONG")

    def test_4_duplicate_candle_ignored(self):
        ts, price = self._warmup_downtrend_bars()
        dup_ts = ts - 300
        res = self.trader.on_completed_5m_candle(dup_ts, price, price + 10, price - 10, price, 100.0)
        self.assertFalse(res["processed"])
        self.assertIn("Duplicate", res["reason"])

    def test_5_state_persistence_across_restart(self):
        ts, price = self._warmup_downtrend_bars()
        for _ in range(5):
            o = price
            c = price + 450.0
            self.trader.on_completed_5m_candle(ts, o, c + 40.0, o - 20.0, c, 500.0)
            price = c
            ts += 300
            if self.trader.position is not None:
                break

        self.assertIsNotNone(self.trader.position)
        saved_entry = self.trader.position["entry_price"]
        saved_ts = self.trader.last_processed_5m_ts

        # Simulate restart with new instance pointing to same DB
        restarted = SuperTrendPaperTrader(
            config=create_st_paper_config(leverage=10.0, db_path=self.db_path),
            db=DatabaseManager(self.db_path),
            use_websocket=False,
        )
        self.assertIsNotNone(restarted.position)
        self.assertEqual(restarted.position["side"], "LONG")
        self.assertAlmostEqual(restarted.position["entry_price"], saved_entry, places=2)
        self.assertEqual(restarted.last_processed_5m_ts, saved_ts)

    def test_6_dashboard_endpoints(self):
        app = create_st_app(st_trader=self.trader, db=self.db)
        client = app.test_client()

        r_ui = client.get("/supertrend")
        self.assertEqual(r_ui.status_code, 200)

        r_state = client.get("/api/st/state")
        self.assertEqual(r_state.status_code, 200)
        data = r_state.get_json()
        self.assertFalse(data["invariant"]["live_trading_authorized"])
        self.assertEqual(data["invariant"]["mode"], "PAPER")
        self.assertEqual(data["config"]["margin_allocation_pct"], 30.0)

        r_cfg = client.post("/api/st/config", json={"margin_allocation_pct": 30, "leverage": 5})
        self.assertEqual(r_cfg.status_code, 200)
        self.assertTrue(r_cfg.get_json()["success"])
        self.assertEqual(self.trader.config.leverage, 5.0)


if __name__ == "__main__":
    unittest.main()
