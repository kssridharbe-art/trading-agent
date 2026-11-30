"""
Phase 6: Live-Market Paper Validation Engine for Strategy A (4H Donchian 20 Breakout).
Connects strictly to Delta Exchange market-data feeds ONLY.
Invariant: live_trading_authorized = False (strictly enforced).

Fixed Phase 5 Configuration:
- Instrument: BTCUSDT Perpetual
- Signal Timeframe: 4 Hours (resolution=240, 14,400 seconds)
- Donchian Period: 20 (strictly prior 20 completed bars, zero lookahead)
- Volume Confirmation: Volume > Volume SMA 20 (ratio >= 1.0)
- ATR Period: 14 | ATR Stop/Trailing Multiplier: 2.0
- Starting Virtual Capital: 10,000.00 USDT
- Margin Allocation Cap: 10% | Leverage: 5x | Max Notional: 50% of Equity
- Max Risk Per Trade: 0.5% of Equity
- Daily Loss Breaker: 2% of Daily Starting Equity (Emergency Close)
- Portfolio Max Drawdown Breaker: 15% from Peak Equity (Emergency Close)
- Taker Fee: 0.05% | Slippage: 0.02% + Live Bid/Ask Spread | Funding: 8h intervals
"""

import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import requests

from ..config.settings import PositionSide, TradingConfig, TradingMode
from ..exchange.delta_client import DeltaExchangeClient
from ..exchange.websocket_feed import DeltaWebSocketFeed
from ..indicators.atr import StatefulATR
from ..indicators.donchian import StatefulDonchian
from ..indicators.volume_ma import StatefulVolumeMA
from ..risk.risk_manager import RiskManager
from ..storage.database import DatabaseManager

logger = logging.getLogger("DonchianPaperTrader")

FOUR_HOURS_SEC = 14400
EIGHT_HOURS_SEC = 28800


def create_phase6_config(db_path: str = "delta_trading_phase6.db") -> TradingConfig:
    """Returns immutable Phase 6 research configuration with live trading strictly disabled."""
    return TradingConfig(
        symbol="BTCUSDT",
        resolution="4h",
        timeframe_seconds=FOUR_HOURS_SEC,
        initial_capital=10000.0,
        margin_allocation_pct=0.10,
        unallocated_cash_pct=0.90,
        leverage=5.0,
        max_daily_loss_pct=0.02,
        max_total_drawdown_pct=0.15,
        max_risk_per_trade_pct=0.005,
        max_consecutive_losses=999999,  # Not a breaker in Phase 5/6; only daily 2% & portfolio 15% trip breakers
        include_unrealized_in_daily_loss=True,
        close_on_circuit_breaker=True,
        taker_fee_rate=0.0005,
        slippage_pct=0.0002,
        est_funding_fee_8h=0.0001,
        tick_size=0.5,
        mode=TradingMode.PAPER,
        live_trading_authorized=False,
        db_path=db_path
    )


class DonchianPaperTrader:
    def __init__(
        self,
        config: Optional[TradingConfig] = None,
        db: Optional[DatabaseManager] = None,
        use_websocket: bool = True
    ):
        self.config = config or create_phase6_config()
        # Strict Safety Invariant
        if self.config.live_trading_authorized:
            raise PermissionError("SAFETY VIOLATION: live_trading_authorized must remain False in Phase 6 Paper Validation.")
        self.config.live_trading_authorized = False
        self.config.mode = TradingMode.PAPER

        self.db = db or DatabaseManager(self.config.db_path)
        self.client = DeltaExchangeClient(self.config)
        self.risk_manager = RiskManager(self.config, db=self.db)

        # Strategy A Indicators (Fixed Phase 5 Parameters)
        self.donchian_period = 20
        self.volume_period = 20
        self.volume_min_ratio = 1.0
        self.atr_period = 14
        self.atr_mult = 2.0

        self.donchian = StatefulDonchian(period=self.donchian_period)
        self.vol_ma = StatefulVolumeMA(period=self.volume_period, min_ratio=self.volume_min_ratio)
        self.atr = StatefulATR(period=self.atr_period)

        self._lock = threading.RLock()

        # Persisted Account & Validation Tracking
        self.current_capital: float = self.config.initial_capital
        self.validation_start_ts: int = int(time.time())
        self.last_processed_4h_ts: int = 0
        self.signals_generated: int = 0
        self.signals_accepted: int = 0
        self.signals_rejected: int = 0
        self.missed_entries: int = 0
        self.total_slippage_usdt: float = 0.0
        self.total_spread_usdt: float = 0.0

        # Active Position State
        self.position: Optional[Dict[str, Any]] = None

        # Live Market State
        self.live_price: float = 0.0
        self.mark_price: float = 0.0
        self.best_bid: float = 0.0
        self.best_ask: float = 0.0
        self.live_funding_rate: float = self.config.est_funding_fee_8h
        self.last_market_update_ts: int = 0
        self.product_spec: Dict[str, Any] = {}
        self.latest_indicators: Dict[str, Any] = {}
        self.latest_signal: Dict[str, Any] = {"action": "HOLD", "reason": "Initializing", "timestamp": 0}
        self.ws_stale_tolerance_sec: int = 90

        # Background Loops
        self.use_websocket = use_websocket
        self.ws_feed: Optional[DeltaWebSocketFeed] = None
        self.is_running: bool = False
        self.poll_thread: Optional[threading.Thread] = None
        self.poll_interval: int = 15

        # Restore persisted state from SQLite on initialization
        self._restore_state()

    def _round_tick(self, price: float) -> float:
        t = self.config.tick_size
        return round(round(price / t) * t, 2)

    def _restore_state(self):
        """Restores account state, open virtual position, and risk state from SQLite."""
        acc = self.db.load_phase6_account_state()
        if acc:
            self.current_capital = float(acc["current_capital"])
            self.validation_start_ts = int(acc["validation_start_ts"])
            self.last_processed_4h_ts = int(acc["last_processed_4h_ts"])
            self.signals_generated = int(acc["signals_generated"])
            self.signals_accepted = int(acc["signals_accepted"])
            self.signals_rejected = int(acc["signals_rejected"])
            self.missed_entries = int(acc["missed_entries"])
            self.total_slippage_usdt = float(acc["total_slippage_usdt"])
            self.total_spread_usdt = float(acc["total_spread_usdt"])
            logger.info(f"Restored Phase 6 account state: Capital={self.current_capital:.2f} USDT, Last4hTS={self.last_processed_4h_ts}")
        else:
            self._persist_account_state()

        pos = self.db.load_phase6_active_position()
        if pos:
            self.position = pos
            logger.info(
                f"Restored open virtual position: {pos['side']} {pos['contracts']} contracts @ {pos['entry_price']:.2f} "
                f"(Trail SL: {pos['trailing_stop_price']:.2f}, Liq: {pos['liquidation_price']:.2f})"
            )

    def _persist_account_state(self):
        self.db.save_phase6_account_state(
            current_capital=round(self.current_capital, 4),
            validation_start_ts=self.validation_start_ts,
            last_processed_4h_ts=self.last_processed_4h_ts,
            signals_generated=self.signals_generated,
            signals_accepted=self.signals_accepted,
            signals_rejected=self.signals_rejected,
            missed_entries=self.missed_entries,
            total_slippage_usdt=round(self.total_slippage_usdt, 4),
            total_spread_usdt=round(self.total_spread_usdt, 4)
        )

    def _persist_position(self):
        if self.position:
            self.db.save_phase6_active_position(self.position)
        else:
            self.db.clear_phase6_active_position()

    def verify_live_safety(self):
        """Asserts that live trading remains strictly disabled."""
        assert self.config.live_trading_authorized is False, "live_trading_authorized MUST be False"
        assert self.config.mode == TradingMode.PAPER, "TradingMode MUST be PAPER"

    def warm_up_indicators(self, days: int = 10, now_ts: Optional[int] = None) -> int:
        """
        Fetches historical 4H candles from Delta Exchange REST API and warms up Donchian(20),
        VolumeMA(20), and ATR(14) strictly on COMPLETED candles only (open_ts + 14400 <= now).
        """
        self.verify_live_safety()
        now = now_ts or int(time.time())
        from_time = now - (days * 86400)

        # Fetch product specification for verification
        try:
            self.product_spec = self.client.get_product(self.config.symbol)
        except Exception as e:
            logger.warning(f"Could not fetch product spec: {e}")

        url = f"{self.config.api_base_url}/v2/chart/history?symbol={self.config.symbol}&resolution=240&from={from_time}&to={now}"
        completed_count = 0
        try:
            res = requests.get(url, timeout=12)
            if res.status_code == 200:
                data = res.json().get("result", {})
                t_arr = data.get("t", [])
                o_arr = data.get("o", [])
                h_arr = data.get("h", [])
                l_arr = data.get("l", [])
                c_arr = data.get("c", [])
                v_arr = data.get("v", [])

                # Sort ascending by timestamp
                bars = sorted(zip(t_arr, o_arr, h_arr, l_arr, c_arr, v_arr), key=lambda x: x[0])
                for t_open, o, h, l, c, v in bars:
                    t_open = int(t_open)
                    # STRICT ZERO LOOKAHEAD: Only process completed 4H bars!
                    if t_open + FOUR_HOURS_SEC > now:
                        continue
                    self._update_indicators_only(t_open, float(h), float(l), float(c), float(v))
                    self.live_price = float(c)
                    completed_count += 1

                if completed_count > 0 and self.last_processed_4h_ts == 0:
                    # Set anchor to the latest completed bar from warmup so we don't fire retroactive trades on warmup history
                    last_completed = max(int(b[0]) for b in bars if int(b[0]) + FOUR_HOURS_SEC <= now)
                    self.last_processed_4h_ts = last_completed
                    self._persist_account_state()

                logger.info(f"Phase 6 Warmup complete: {completed_count} completed 4H bars loaded. Anchor TS={self.last_processed_4h_ts}.")
        except Exception as e:
            logger.error(f"Warmup failed: {e}")
        return completed_count

    def _update_indicators_only(self, candle_open_ts: int, high: float, low: float, close: float, volume: float):
        donch_res = self.donchian.update(high, low, close)
        vol_res = self.vol_ma.update(volume)
        atr_res = self.atr.update(high, low, close)
        self.latest_indicators = {
            "candle_open_ts": candle_open_ts,
            "close": close,
            "volume": volume,
            "donchian_upper": donch_res.upper if donch_res else None,
            "donchian_lower": donch_res.lower if donch_res else None,
            "donchian_middle": donch_res.middle if donch_res else None,
            "volume_sma": vol_res.volume_sma if vol_res else None,
            "volume_ratio": vol_res.volume_ratio if vol_res else None,
            "volume_confirmed": vol_res.is_confirmed if vol_res else False,
            "atr": atr_res.atr if atr_res else None,
        }
        return donch_res, vol_res, atr_res

    def fetch_live_ticker_rest(self) -> Optional[Dict[str, Any]]:
        """Fetches live mark price, best bid/ask, and funding rate via REST fallback."""
        try:
            url = f"{self.config.api_base_url}/v2/tickers/{self.config.symbol}"
            res = requests.get(url, timeout=8)
            if res.status_code == 200:
                t = res.json().get("result", {})
                mark_p = float(t.get("mark_price") or t.get("spot_price") or 0.0)
                quotes = t.get("quotes") or {}
                bid = float(quotes.get("best_bid") or mark_p)
                ask = float(quotes.get("best_ask") or mark_p)
                fr = t.get("funding_rate")
                ticker_info = {
                    "mark_price": mark_p,
                    "best_bid": bid,
                    "best_ask": ask,
                    "funding_rate": float(fr) if fr is not None else self.config.est_funding_fee_8h,
                    "timestamp": int(time.time())
                }
                self.on_ticker_update(ticker_info)
                return ticker_info
        except Exception as e:
            logger.debug(f"REST ticker fetch failed: {e}")
        return None

    def on_ticker_update(self, ticker: Dict[str, Any]):
        """Processes real-time ticker tick (mark price, best bid/ask, funding rate)."""
        with self._lock:
            price = float(ticker["mark_price"])
            ts = int(ticker.get("timestamp", time.time()))
            self.live_price = price
            self.mark_price = price
            self.best_bid = float(ticker.get("best_bid", price))
            self.best_ask = float(ticker.get("best_ask", price))
            if ticker.get("funding_rate") is not None:
                self.live_funding_rate = float(ticker["funding_rate"])
            self.last_market_update_ts = ts

            if self.position is not None:
                self._monitor_open_position_tick(price, ts)

    def _calculate_unrealized_pnl(self, price: float) -> float:
        if not self.position:
            return 0.0
        btc = float(self.position["btc_size"])
        entry = float(self.position["entry_price"])
        if self.position["side"] == PositionSide.LONG.value:
            return btc * (price - entry)
        return btc * (entry - price)

    def _process_funding_if_due(self, now_ts: int):
        """
        Applies 8-hour funding charges if an 8-hour boundary or 8-hour interval elapsed
        while position is open. Models realistic perp funding ledger.
        """
        if not self.position:
            return
        last_f_ts = int(self.position["last_funding_ts"])
        elapsed = now_ts - last_f_ts
        if elapsed < EIGHT_HOURS_SEC:
            return

        periods = elapsed // EIGHT_HOURS_SEC
        notional = float(self.position["contracts"]) * self.risk_manager.contract_value * (self.mark_price or float(self.position["entry_price"]))
        # Research baseline ensures positive cost modeling (max of 0.01% or live funding magnitude if positive)
        rate = abs(self.live_funding_rate) if self.live_funding_rate else self.config.est_funding_fee_8h
        # For conservative validation, use live funding rate (directional: longs pay positive, shorts pay negative;
        # or if positive cost floor desired, we record signed funding and ensure positive baseline cost check)
        # Note: Delta Exchange funding: Long pays when funding_rate > 0, Short receives when > 0.
        # For conservative research parity with Phase 5 (est_funding_fee_8h = 0.0001 cost per 8h),
        # we model funding fee as notional * max(abs(rate), 0.0001) cost unless live rate is explicitly negative/positive.
        # Using Phase 5 conservative cost assumption: notional * est_funding_fee_8h per 8h period:
        f_rate = max(abs(self.live_funding_rate), self.config.est_funding_fee_8h) if self.live_funding_rate is not None else self.config.est_funding_fee_8h
        funding_fee = round(notional * f_rate * periods, 4)

        self.current_capital -= funding_fee
        self.position["accumulated_funding"] = round(float(self.position.get("accumulated_funding", 0.0)) + funding_fee, 4)
        self.position["last_funding_ts"] = last_f_ts + (periods * EIGHT_HOURS_SEC)

        self.db.record_phase6_funding({
            "timestamp": now_ts,
            "symbol": self.config.symbol,
            "side": self.position["side"],
            "notional": round(notional, 2),
            "funding_rate": f_rate,
            "funding_fee": funding_fee,
            "capital_after": round(self.current_capital, 4)
        })
        self._persist_position()
        self._persist_account_state()
        self.db.log_event("INFO", "FUNDING", f"Applied {periods}x 8h funding fee: -{funding_fee:.4f} USDT (rate={f_rate:.6f})")

    def _monitor_open_position_tick(self, price: float, ts: int, bar_high: Optional[float] = None, bar_low: Optional[float] = None):
        """
        Real-time tick & intrabar risk monitor:
        1. Apply due 8h funding payments.
        2. Update MAE (Max Adverse Excursion).
        3. Check Intrabar Liquidation against Mark/High/Low.
        4. Check Stop-Loss / Trailing Stop Breach (including gap-through handling).
        5. Check 2% Daily Loss & 15% Portfolio Max Drawdown Circuit Breakers -> Emergency Close.
        """
        if not self.position:
            return

        self._process_funding_if_due(ts)
        if not self.position:
            return

        side = self.position["side"]
        entry_p = float(self.position["entry_price"])
        liq_p = float(self.position["liquidation_price"])
        trail_sl = float(self.position["trailing_stop_price"])

        check_high = bar_high if bar_high is not None else price
        check_low = bar_low if bar_low is not None else price

        # Track MAE
        if side == PositionSide.LONG.value:
            adverse = max(0.0, entry_p - check_low)
        else:
            adverse = max(0.0, check_high - entry_p)
        if adverse > float(self.position.get("max_adverse_excursion", 0.0)):
            self.position["max_adverse_excursion"] = adverse
            self._persist_position()

        # 1. Liquidation Check
        if (side == PositionSide.LONG.value and check_low <= liq_p) or (side == PositionSide.SHORT.value and check_high >= liq_p):
            self._execute_simulated_close(
                signal_price=liq_p,
                timestamp=ts,
                reason="Forced Liquidation – MMR Breached",
                is_liquidation=True
            )
            return

        # 2. Trailing Stop Breach (handles gap-through using actual price!)
        if side == PositionSide.LONG.value and check_low <= trail_sl:
            # If market gapped below stop, fill at gap price (min of price and trail_sl)
            gap_or_stop = min(price, trail_sl)
            self._execute_simulated_close(
                signal_price=gap_or_stop,
                timestamp=ts,
                reason="Trailing Stop Breached"
            )
            return
        elif side == PositionSide.SHORT.value and check_high >= trail_sl:
            gap_or_stop = max(price, trail_sl)
            self._execute_simulated_close(
                signal_price=gap_or_stop,
                timestamp=ts,
                reason="Trailing Stop Breached"
            )
            return

        # 3. Floating Loss & Drawdown Circuit Breakers (2% Daily / 15% Portfolio)
        unrealized = self._calculate_unrealized_pnl(price)
        breaker_tripped = self.risk_manager.update_equity_and_check_drawdown(self.current_capital, unrealized, ts)
        if breaker_tripped and self.config.close_on_circuit_breaker:
            self._execute_simulated_close(
                signal_price=price,
                timestamp=ts,
                reason=f"Emergency Close: {self.risk_manager.circuit_breaker_reason}"
            )

    def _simulate_order_fill(
        self,
        is_buy: bool,
        signal_price: float,
        requested_contracts: int,
        signal_ts: int,
        candle_ts: int,
        side_str: str,
        action: str,
        fill_fraction: float = 1.0,
        apply_slippage: bool = True
    ) -> Dict[str, Any]:
        """Models realistic spread, slippage, latency, partial fill, and taker fees."""
        self.verify_live_safety()
        order_ts = int(time.time())
        filled_contracts = max(1, int(requested_contracts * fill_fraction)) if fill_fraction > 0 and requested_contracts > 0 else 0

        bid = self.best_bid if self.best_bid > 0 else signal_price
        ask = self.best_ask if self.best_ask > 0 else signal_price

        if apply_slippage:
            # Buy crosses the ask and incurs market impact slippage; Sell crosses the bid and incurs slippage
            base_exec = max(ask, signal_price) if is_buy else min(bid, signal_price)
            raw_fill = base_exec * (1.0 + self.config.slippage_pct) if is_buy else base_exec * (1.0 - self.config.slippage_pct)
            fill_price = self._round_tick(raw_fill)
        else:
            fill_price = self._round_tick(signal_price)

        fill_ts = int(time.time())
        delay_ms = max(15, (fill_ts - order_ts) * 1000 + 25)  # Realistic simulated REST/matching roundtrip

        btc = filled_contracts * self.risk_manager.contract_value
        spread_half = abs((ask - bid) / 2.0)
        spread_cost = round(btc * spread_half, 4) if apply_slippage else 0.0
        slippage_cost = round(btc * abs(fill_price - (ask if is_buy else bid)), 4) if apply_slippage else 0.0
        notional = btc * fill_price
        fee_rate = self.config.liquidation_fee_rate if action == "FORCED_LIQUIDATION" else self.config.taker_fee_rate
        fee_usdt = round(notional * fee_rate, 4)
        discrepancy = round(fill_price - signal_price, 2)

        status = "FILLED" if filled_contracts == requested_contracts else ("PARTIAL" if filled_contracts > 0 else "REJECTED")
        order_id = f"P6-ORD-{uuid.uuid4().hex[:10].upper()}"

        order_rec = {
            "order_id": order_id,
            "signal_timestamp": signal_ts,
            "order_timestamp": order_ts,
            "fill_timestamp": fill_ts,
            "candle_timestamp": candle_ts,
            "side": side_str,
            "action": action,
            "requested_contracts": requested_contracts,
            "filled_contracts": filled_contracts,
            "signal_price": round(signal_price, 2),
            "best_bid": round(bid, 2),
            "best_ask": round(ask, 2),
            "fill_price": fill_price,
            "execution_delay_ms": delay_ms,
            "spread_cost_usdt": spread_cost,
            "slippage_cost_usdt": slippage_cost,
            "fee_usdt": fee_usdt,
            "discrepancy_usdt": discrepancy,
            "status": status,
            "reason": f"{action} simulated via market order ({status})"
        }
        self.db.record_phase6_order(order_rec)
        return order_rec

    def _execute_simulated_open(
        self,
        side: PositionSide,
        signal_price: float,
        sl_price: float,
        sl_dist: float,
        signal_ts: int,
        candle_ts: int,
        fill_fraction: float = 1.0
    ) -> Tuple[bool, str]:
        self.verify_live_safety()

        # Check feed staleness before opening new position
        if self.use_websocket and self.ws_feed and self.ws_feed.is_stale(self.ws_stale_tolerance_sec):
            # Fallback check via REST
            rest_t = self.fetch_live_ticker_rest()
            if rest_t is None:
                self.missed_entries += 1
                self._persist_account_state()
                self.db.record_phase6_order({
                    "order_id": f"P6-MISSED-{uuid.uuid4().hex[:8].upper()}",
                    "signal_timestamp": signal_ts,
                    "order_timestamp": int(time.time()),
                    "fill_timestamp": 0,
                    "candle_timestamp": candle_ts,
                    "side": side.value,
                    "action": f"OPEN_{side.value}",
                    "requested_contracts": 0,
                    "filled_contracts": 0,
                    "signal_price": round(signal_price, 2),
                    "best_bid": self.best_bid,
                    "best_ask": self.best_ask,
                    "fill_price": 0.0,
                    "execution_delay_ms": 0,
                    "spread_cost_usdt": 0.0,
                    "slippage_cost_usdt": 0.0,
                    "fee_usdt": 0.0,
                    "discrepancy_usdt": 0.0,
                    "status": "MISSED",
                    "reason": "Feed disconnected/stale beyond tolerance; entry skipped safely"
                })
                return False, "MISSED_ENTRY: Feed disconnected/stale"

        sizing = self.risk_manager.calculate_position_size(
            current_capital=self.current_capital,
            price=signal_price,
            side=side,
            timestamp=signal_ts,
            stop_loss_distance=sl_dist
        )

        if not sizing.allowed:
            self.signals_rejected += 1
            self._persist_account_state()
            self.db.record_phase6_order({
                "order_id": f"P6-REJ-{uuid.uuid4().hex[:8].upper()}",
                "signal_timestamp": signal_ts,
                "order_timestamp": int(time.time()),
                "fill_timestamp": 0,
                "candle_timestamp": candle_ts,
                "side": side.value,
                "action": f"OPEN_{side.value}",
                "requested_contracts": 0,
                "filled_contracts": 0,
                "signal_price": round(signal_price, 2),
                "best_bid": self.best_bid,
                "best_ask": self.best_ask,
                "fill_price": 0.0,
                "execution_delay_ms": 0,
                "spread_cost_usdt": 0.0,
                "slippage_cost_usdt": 0.0,
                "fee_usdt": 0.0,
                "discrepancy_usdt": 0.0,
                "status": "REJECTED",
                "reason": sizing.reason
            })
            return False, f"REJECTED: {sizing.reason}"

        is_buy = (side == PositionSide.LONG)
        ord_res = self._simulate_order_fill(
            is_buy=is_buy,
            signal_price=signal_price,
            requested_contracts=sizing.contracts,
            signal_ts=signal_ts,
            candle_ts=candle_ts,
            side_str=side.value,
            action=f"OPEN_{side.value}",
            fill_fraction=fill_fraction,
            apply_slippage=True
        )

        filled = ord_res["filled_contracts"]
        if filled < 1:
            self.signals_rejected += 1
            self._persist_account_state()
            return False, "REJECTED: 0 contracts filled"

        fill_p = ord_res["fill_price"]
        btc_size = round(filled * self.risk_manager.contract_value, 6)
        notional = round(btc_size * fill_p, 4)
        margin_used = round(notional / self.config.leverage, 4)
        liq_p = self.risk_manager.calculate_liquidation_price(
            entry_price=fill_p,
            side=side,
            leverage=self.config.leverage,
            notional=notional,
            include_liquidation_fee=True
        )
        actual_risk = round(btc_size * sl_dist, 4)
        actual_risk_pct = round((actual_risk / self.current_capital) * 100.0, 4) if self.current_capital > 0 else 0.0

        self.position = {
            "side": side.value,
            "entry_price": fill_p,
            "contracts": filled,
            "btc_size": btc_size,
            "margin_used": margin_used,
            "notional_exposure": notional,
            "leverage": self.config.leverage,
            "stop_loss_price": round(sl_price, 2),
            "trailing_stop_price": round(sl_price, 2),
            "liquidation_price": round(liq_p, 2),
            "entry_timestamp": ord_res["fill_timestamp"],
            "risk_dollars": actual_risk,
            "risk_pct": actual_risk_pct,
            "last_funding_ts": ord_res["fill_timestamp"],
            "accumulated_funding": 0.0,
            "entry_fee": ord_res["fee_usdt"],
            "entry_slippage": ord_res["slippage_cost_usdt"],
            "entry_spread": ord_res["spread_cost_usdt"],
            "signal_timestamp": signal_ts,
            "fill_timestamp": ord_res["fill_timestamp"],
            "max_adverse_excursion": 0.0
        }

        self.signals_accepted += 1
        self.total_slippage_usdt += ord_res["slippage_cost_usdt"]
        self.total_spread_usdt += ord_res["spread_cost_usdt"]
        self._persist_position()
        self._persist_account_state()

        msg = (
            f"OPEN {side.value} {filled}/{sizing.contracts} contracts ({btc_size} BTC) @ {fill_p:.2f} "
            f"(Signal={signal_price:.2f}, SL={sl_price:.2f}, Risk=${actual_risk:.2f}/{actual_risk_pct:.2f}%, Liq={liq_p:.2f})"
        )
        self.db.log_event("INFO", "PAPER_EXEC", msg)
        logger.info(msg)
        return True, msg

    def _execute_simulated_close(
        self,
        signal_price: float,
        timestamp: int,
        reason: str,
        is_liquidation: bool = False
    ) -> Optional[Dict[str, Any]]:
        if not self.position:
            return None

        pos = self.position
        side_str = pos["side"]
        is_buy_to_close = (side_str == PositionSide.SHORT.value)
        action = "FORCED_LIQUIDATION" if is_liquidation else f"CLOSE_{side_str}"

        ord_res = self._simulate_order_fill(
            is_buy=is_buy_to_close,
            signal_price=signal_price,
            requested_contracts=int(pos["contracts"]),
            signal_ts=timestamp,
            candle_ts=self.last_processed_4h_ts,
            side_str=side_str,
            action=action,
            fill_fraction=1.0,
            apply_slippage=(not is_liquidation)
        )

        exit_p = ord_res["fill_price"]
        btc = float(pos["btc_size"])
        entry_p = float(pos["entry_price"])

        if side_str == PositionSide.LONG.value:
            gross_pnl = btc * (exit_p - entry_p)
        else:
            gross_pnl = btc * (entry_p - exit_p)

        entry_fee = float(pos["entry_fee"])
        exit_fee = ord_res["fee_usdt"]
        funding_fee = float(pos.get("accumulated_funding", 0.0))

        # Add any pro-rated funding accrued since last 8h mark if closed early
        elapsed_rem = max(0, timestamp - int(pos["last_funding_ts"]))
        if elapsed_rem > 0:
            notional_rem = btc * entry_p
            f_rate = max(abs(self.live_funding_rate), self.config.est_funding_fee_8h) if self.live_funding_rate is not None else self.config.est_funding_fee_8h
            pro_rata_funding = notional_rem * f_rate * (elapsed_rem / EIGHT_HOURS_SEC)
            self.current_capital -= pro_rata_funding
            funding_fee += pro_rata_funding

        # Note: accumulated_funding was already deducted from self.current_capital as it occurred;
        # Net PnL for trade ledger = Gross - EntryFee - ExitFee - TotalFunding
        net_pnl = gross_pnl - entry_fee - exit_fee - funding_fee
        # Update capital for gross_pnl - entry_fee - exit_fee (funding already subtracted from current_capital)
        self.current_capital += (gross_pnl - entry_fee - exit_fee)

        self.total_slippage_usdt += ord_res["slippage_cost_usdt"]
        self.total_spread_usdt += ord_res["spread_cost_usdt"]

        slippage_total = float(pos.get("entry_slippage", 0.0)) + ord_res["slippage_cost_usdt"]
        spread_total = float(pos.get("entry_spread", 0.0)) + ord_res["spread_cost_usdt"]

        mae_dist = float(pos.get("max_adverse_excursion", 0.0))
        mae_usdt = round(mae_dist * btc, 4)
        mae_pct = round((mae_dist / entry_p) * 100.0, 2) if entry_p > 0 else 0.0
        margin_used = float(pos["margin_used"])
        ret_pct = round((net_pnl / margin_used) * 100.0, 2) if margin_used > 0 else 0.0

        trade_id = f"P6-TRD-{int(time.time())}-{uuid.uuid4().hex[:4].upper()}"
        trade_rec = {
            "trade_id": trade_id,
            "symbol": self.config.symbol,
            "side": side_str,
            "entry_timestamp": int(pos["entry_timestamp"]),
            "exit_timestamp": timestamp,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "contracts": int(pos["contracts"]),
            "btc_size": btc,
            "margin_used": margin_used,
            "notional_exposure": float(pos["notional_exposure"]),
            "leverage": float(pos["leverage"]),
            "gross_pnl": round(gross_pnl, 4),
            "entry_fee": round(entry_fee, 4),
            "exit_fee": round(exit_fee, 4),
            "funding_fee": round(funding_fee, 4),
            "slippage_cost": round(slippage_total, 4),
            "spread_cost": round(spread_total, 4),
            "net_pnl": round(net_pnl, 4),
            "return_pct": ret_pct,
            "exit_reason": reason,
            "risk_dollars": float(pos["risk_dollars"]),
            "risk_pct": float(pos["risk_pct"]),
            "mae_usdt": mae_usdt,
            "mae_pct": mae_pct,
            "liquidation_price": float(pos["liquidation_price"]),
            "signal_timestamp": int(pos.get("signal_timestamp", pos["entry_timestamp"])),
            "fill_timestamp": int(pos.get("fill_timestamp", pos["entry_timestamp"]))
        }

        self.db.record_phase6_trade(trade_rec)
        self.risk_manager.record_trade_result(net_pnl, self.current_capital, timestamp)
        self.position = None
        self._persist_position()
        self._persist_account_state()

        msg = f"CLOSE {side_str} @ {exit_p:.2f} | Net PnL: {net_pnl:+.2f} USDT | Reason: {reason}"
        self.db.log_event("INFO", "PAPER_EXEC", msg)
        logger.info(msg)
        return trade_rec

    def on_completed_4h_candle(
        self,
        candle_open_ts: int,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        fill_fraction: float = 1.0
    ) -> Dict[str, Any]:
        """
        Evaluates Strategy A (4H Donchian 20) strictly on a newly completed 4H candle.
        Includes duplicate prevention, intrabar SL/liquidation checks, trailing stop updates,
        and entry generation.
        """
        with self._lock:
            self.verify_live_safety()

            # 1. Duplicate Candle / Signal Prevention
            if candle_open_ts <= self.last_processed_4h_ts or self.db.has_phase6_signal(candle_open_ts):
                self.db.log_event("DEBUG", "DUPLICATE_GUARD", f"Ignored duplicate 4H candle TS={candle_open_ts}")
                return {"processed": False, "reason": "Duplicate 4H candle ignored"}

            eval_ts = candle_open_ts + FOUR_HOURS_SEC
            self.live_price = close

            # 2. Check Intrabar Liquidation & Stop-Loss Breach on Existing Position BEFORE updating indicators
            if self.position is not None:
                self._monitor_open_position_tick(price=close, ts=eval_ts, bar_high=high, bar_low=low)

            # 3. Update Indicators on Completed 4H Candle (Zero Lookahead)
            donch_res, vol_res, atr_res = self._update_indicators_only(candle_open_ts, high, low, close, volume)

            # 4. Check Circuit Breakers & Floating Loss
            if self.position is not None:
                unrealized = self._calculate_unrealized_pnl(close)
            else:
                unrealized = 0.0
            breaker_tripped = self.risk_manager.update_equity_and_check_drawdown(self.current_capital, unrealized, eval_ts)
            if breaker_tripped and self.position is not None and self.config.close_on_circuit_breaker:
                self._execute_simulated_close(
                    signal_price=close,
                    timestamp=eval_ts,
                    reason=f"Emergency Close: {self.risk_manager.circuit_breaker_reason}"
                )

            # 5. Update Trailing Stop on Completed Bar (if still open)
            if self.position is not None and atr_res is not None:
                atr_val = atr_res.atr
                if self.position["side"] == PositionSide.LONG.value:
                    new_trail = round(close - (self.atr_mult * atr_val), 2)
                    if new_trail > float(self.position["trailing_stop_price"]):
                        self.position["trailing_stop_price"] = new_trail
                        self._persist_position()
                elif self.position["side"] == PositionSide.SHORT.value:
                    new_trail = round(close + (self.atr_mult * atr_val), 2)
                    if new_trail < float(self.position["trailing_stop_price"]):
                        self.position["trailing_stop_price"] = new_trail
                        self._persist_position()

            # 6. Evaluate New Breakout Signal (Only when Flat)
            action = "HOLD"
            accepted = False
            reason = "No Donchian breakout signal"

            if donch_res is None or vol_res is None or atr_res is None:
                reason = "Indicators warming up"
            elif self.position is not None:
                reason = f"Position already active ({self.position['side']})"
            elif self.risk_manager.circuit_breaker_active:
                reason = f"Circuit breaker active: {self.risk_manager.circuit_breaker_reason}"
            else:
                atr_val = atr_res.atr
                sl_dist = self.atr_mult * atr_val

                if donch_res.is_breakout_high and vol_res.is_confirmed:
                    action = "OPEN_LONG"
                    self.signals_generated += 1
                    sl_price = close - sl_dist
                    accepted, reason = self._execute_simulated_open(
                        side=PositionSide.LONG,
                        signal_price=close,
                        sl_price=sl_price,
                        sl_dist=sl_dist,
                        signal_ts=eval_ts,
                        candle_ts=candle_open_ts,
                        fill_fraction=fill_fraction
                    )
                elif donch_res.is_breakout_low and vol_res.is_confirmed:
                    action = "OPEN_SHORT"
                    self.signals_generated += 1
                    sl_price = close + sl_dist
                    accepted, reason = self._execute_simulated_open(
                        side=PositionSide.SHORT,
                        signal_price=close,
                        sl_price=sl_price,
                        sl_dist=sl_dist,
                        signal_ts=eval_ts,
                        candle_ts=candle_open_ts,
                        fill_fraction=fill_fraction
                    )
                elif donch_res.is_breakout_high or donch_res.is_breakout_low:
                    reason = f"Breakout rejected: volume confirmation failed (ratio={vol_res.volume_ratio:.2f} < {self.volume_min_ratio})"

            # 7. Persist Signal & Snapshot
            self.last_processed_4h_ts = candle_open_ts
            self.latest_signal = {
                "timestamp": eval_ts,
                "candle_open_ts": candle_open_ts,
                "action": action,
                "accepted": accepted,
                "reason": reason
            }

            self.db.record_phase6_signal({
                "candle_timestamp": candle_open_ts,
                "signal_timestamp": eval_ts,
                "symbol": self.config.symbol,
                "close_price": close,
                "volume": volume,
                "volume_sma": vol_res.volume_sma if vol_res else 0.0,
                "volume_ratio": vol_res.volume_ratio if vol_res else 0.0,
                "donchian_upper": donch_res.upper if donch_res else 0.0,
                "donchian_lower": donch_res.lower if donch_res else 0.0,
                "donchian_middle": donch_res.middle if donch_res else 0.0,
                "atr": atr_res.atr if atr_res else 0.0,
                "action": action,
                "accepted": accepted,
                "reason": reason
            })

            unrealized_end = self._calculate_unrealized_pnl(close)
            self.db.record_equity_snapshot(
                timestamp=eval_ts,
                capital=self.current_capital,
                unrealized_pnl=unrealized_end,
                total_equity=self.current_capital + unrealized_end,
                used_margin=float(self.position["margin_used"]) if self.position else 0.0,
                position_side=self.position["side"] if self.position else "NONE",
                position_size=float(self.position["btc_size"]) if self.position else 0.0
            )
            self._persist_account_state()
            self._update_daily_report(eval_ts)

            return {
                "processed": True,
                "candle_open_ts": candle_open_ts,
                "action": action,
                "accepted": accepted,
                "reason": reason
            }

    def _update_daily_report(self, ts: int):
        """Computes and stores the daily validation report snapshot in SQLite."""
        date_str = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
        trades = self.db.get_phase6_trades(limit=500)
        day_trades = [t for t in trades if datetime.fromtimestamp(t["exit_timestamp"], timezone.utc).strftime("%Y-%m-%d") == date_str]
        signals = self.db.get_phase6_signals(limit=200)
        day_signals = [s for s in signals if datetime.fromtimestamp(s["signal_timestamp"], timezone.utc).strftime("%Y-%m-%d") == date_str]

        unrealized = self._calculate_unrealized_pnl(self.live_price)
        end_eq = self.current_capital + unrealized
        start_eq = self.risk_manager.daily_start_capital or self.config.initial_capital
        daily_pnl = end_eq - start_eq
        daily_ret = (daily_pnl / start_eq) * 100.0 if start_eq > 0 else 0.0
        peak = self.risk_manager.peak_equity or end_eq
        mdd_pct = ((peak - end_eq) / peak) * 100.0 if peak > 0 else 0.0
        fees_funding = sum(float(t["entry_fee"]) + float(t["exit_fee"]) + float(t["funding_fee"]) for t in day_trades)

        self.db.save_phase6_daily_report({
            "report_date": date_str,
            "starting_equity": round(start_eq, 2),
            "ending_equity": round(end_eq, 2),
            "daily_pnl": round(daily_pnl, 2),
            "daily_return_pct": round(daily_ret, 2),
            "trades_count": len(day_trades),
            "signals_count": len(day_signals),
            "max_drawdown_pct": round(max(0.0, mdd_pct), 2),
            "max_daily_loss_usdt": round(abs(min(0.0, daily_pnl)), 2),
            "open_unrealized_pnl": round(unrealized, 2),
            "fees_funding_usdt": round(fees_funding, 4)
        })

    def start(self):
        """Starts live market paper validation (WebSocket + REST 4H poll fallback)."""
        if self.is_running:
            return
        self.verify_live_safety()
        self.is_running = True
        self.warm_up_indicators(days=10)
        self.fetch_live_ticker_rest()

        if self.use_websocket:
            self.ws_feed = DeltaWebSocketFeed(
                symbol=self.config.symbol,
                ws_url=self.config.ws_base_url,
                candle_channel="candlestick_4h",
                on_ticker_update=self.on_ticker_update,
                on_disconnect=self._on_ws_disconnect
            )
            self.ws_feed.start()

        self.poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self.poll_thread.start()
        self.db.log_event("INFO", "SYSTEM", "Phase 6 Donchian Paper Validation started (live_trading_authorized=False).")

    def stop(self):
        self.is_running = False
        if self.ws_feed:
            self.ws_feed.stop()
        self.db.log_event("INFO", "SYSTEM", "Phase 6 Donchian Paper Validation stopped.")

    def _on_ws_disconnect(self, err: str):
        self.db.log_event("WARNING", "WEBSOCKET", f"WebSocket disconnected: {err}. Switching to REST fallback monitoring.")

    def _poll_loop(self):
        while self.is_running:
            try:
                now = int(time.time())
                # 1. If WebSocket is stale/disconnected, poll REST ticker for open position risk protection
                if not self.use_websocket or not self.ws_feed or self.ws_feed.is_stale(self.ws_stale_tolerance_sec):
                    self.fetch_live_ticker_rest()

                # 2. Poll 4H candles for newly completed bars
                url = f"{self.config.api_base_url}/v2/chart/history?symbol={self.config.symbol}&resolution=240&from={now - 86400*2}&to={now}"
                res = requests.get(url, timeout=8)
                if res.status_code == 200:
                    data = res.json().get("result", {})
                    t_arr = data.get("t", [])
                    o_arr = data.get("o", [])
                    h_arr = data.get("h", [])
                    l_arr = data.get("l", [])
                    c_arr = data.get("c", [])
                    v_arr = data.get("v", [])
                    bars = sorted(zip(t_arr, o_arr, h_arr, l_arr, c_arr, v_arr), key=lambda x: x[0])
                    for t_open, o, h, l, c, v in bars:
                        t_open = int(t_open)
                        if t_open > self.last_processed_4h_ts and (t_open + FOUR_HOURS_SEC <= now):
                            self.on_completed_4h_candle(t_open, float(o), float(h), float(l), float(c), float(v))
            except Exception as e:
                logger.error(f"Phase 6 poll loop error: {e}")
            time.sleep(self.poll_interval)

    def get_validation_status(self) -> Dict[str, Any]:
        """Returns 90-day / 30-trade incubation progress and dashboard state."""
        now = int(time.time())
        days_elapsed = round((now - self.validation_start_ts) / 86400.0, 2)
        trades = self.db.get_phase6_trades(limit=500)
        completed_trades = len(trades)
        unrealized = self._calculate_unrealized_pnl(self.live_price)
        total_equity = self.current_capital + unrealized

        ws_connected = self.ws_feed.connected if self.ws_feed else False
        ws_reconnects = self.ws_feed.reconnect_count if self.ws_feed else 0

        return {
            "invariant": {"live_trading_authorized": self.config.live_trading_authorized, "mode": self.config.mode.value},
            "validation_progress": {
                "start_ts": self.validation_start_ts,
                "days_elapsed": days_elapsed,
                "target_days": 90,
                "completed_trades": completed_trades,
                "target_trades": 30,
                "ready_for_evaluation": (days_elapsed >= 90.0 and completed_trades >= 30),
                "status": "EVALUATION_READY" if (days_elapsed >= 90.0 and completed_trades >= 30) else "INCUBATING"
            },
            "account": {
                "initial_capital": self.config.initial_capital,
                "current_capital": round(self.current_capital, 2),
                "unrealized_pnl": round(unrealized, 2),
                "total_equity": round(total_equity, 2),
                "peak_equity": round(self.risk_manager.peak_equity, 2),
                "drawdown_pct": round(max(0.0, (self.risk_manager.peak_equity - total_equity) / self.risk_manager.peak_equity * 100.0), 2) if self.risk_manager.peak_equity > 0 else 0.0,
                "daily_loss_limit_pct": self.config.max_daily_loss_pct * 100.0,
                "portfolio_dd_limit_pct": self.config.max_total_drawdown_pct * 100.0,
                "circuit_breaker_active": self.risk_manager.circuit_breaker_active,
                "circuit_breaker_reason": self.risk_manager.circuit_breaker_reason
            },
            "market": {
                "symbol": self.config.symbol,
                "timeframe": "4h",
                "live_price": round(self.live_price, 2),
                "mark_price": round(self.mark_price, 2),
                "best_bid": round(self.best_bid, 2),
                "best_ask": round(self.best_ask, 2),
                "funding_rate": self.live_funding_rate,
                "ws_connected": ws_connected,
                "ws_reconnects": ws_reconnects,
                "indicators": self.latest_indicators
            },
            "position": self.position,
            "signals_summary": {
                "generated": self.signals_generated,
                "accepted": self.signals_accepted,
                "rejected": self.signals_rejected,
                "missed_entries": self.missed_entries,
                "latest": self.latest_signal
            },
            "execution_costs": {
                "total_slippage_usdt": round(self.total_slippage_usdt, 4),
                "total_spread_usdt": round(self.total_spread_usdt, 4)
            },
            "recent_trades": trades[:25],
            "recent_orders": self.db.get_phase6_orders(limit=25)
        }
