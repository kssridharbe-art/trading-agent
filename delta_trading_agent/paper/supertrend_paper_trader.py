"""
SuperTrend + EMA9 Paper Trading Engine (5-Minute BTCUSD Perpetual).
Master Prompt implementation — paper mode only.
Invariant: live_trading_authorized = False (strictly enforced throughout).

Strategy Rules (Section 3–5 of Master Prompt):
  LONG  : SuperTrend flips RED→GREEN on completed 5m candle + EMA9 Method A (close > EMA9)
  SHORT : SuperTrend flips GREEN→RED on completed 5m candle + EMA9 Method A (close < EMA9)
  EXIT  : Opposite SuperTrend reversal on completed candle (not a fixed price stop)
  REVERSE: After confirmed close, check EMA; if confirmed → open opposite; else stay CASH

Capital / Risk (Section 7):
  - 70% margin allocation per trade
  - 30% unallocated always
  - Configurable leverage
  - Daily loss limit
  - Consecutive-loss circuit breaker
  - Liquidation price monitoring
  - Duplicate signal prevention per candle
"""

import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

from ..config.settings import EMAMethod, PositionSide, TradingConfig, TradingMode
from ..exchange.delta_client import DeltaExchangeClient
from ..exchange.websocket_feed import DeltaWebSocketFeed
from ..indicators.ema import calculate_ema, EMAResult
from ..indicators.supertrend import calculate_supertrend, SuperTrendResult
from ..risk.risk_manager import RiskManager
from ..signals.signal_generator import SignalGenerator, TradingSignal, SignalType
from ..storage.database import DatabaseManager

logger = logging.getLogger("STpaperTrader")

FIVE_MIN_SEC = 300
EIGHT_HOURS_SEC = 28800


def create_st_paper_config(
    leverage: float = 10.0,
    db_path: str = "delta_trading_st.db"
) -> TradingConfig:
    """Returns SuperTrend paper-trading configuration. All parameters configurable."""
    return TradingConfig(
        symbol="BTCUSDT",
        resolution="5m",
        timeframe_seconds=FIVE_MIN_SEC,
        supertrend_length=10,
        supertrend_factor=3.0,
        ema_period=9,
        ema_method=EMAMethod.METHOD_C,   # Default testing configuration: Method C (Close + Slope)
        initial_capital=10000.0,
        margin_allocation_pct=0.30,       # User requested: 30% of capital per trade
        unallocated_cash_pct=0.70,
        leverage=leverage,
        max_daily_loss_pct=0.05,          # 5% daily loss limit (configurable)
        max_consecutive_losses=3,          # Circuit breaker after 3 consecutive losses
        max_total_drawdown_pct=0.20,
        max_risk_per_trade_pct=0.30,       # Aligned with 30% margin allocation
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


class SuperTrendPaperTrader:
    """
    Live-market paper trading engine for the SuperTrend(10,3) + EMA9 strategy
    on BTCUSD 5-minute perpetual.

    Processes completed 5m candles only. Maintains full state in SQLite.
    Recovers automatically after restart.
    """

    # -------------------------------------------------------------------
    # Init
    # -------------------------------------------------------------------
    def __init__(
        self,
        config: Optional[TradingConfig] = None,
        db: Optional[DatabaseManager] = None,
        use_websocket: bool = True
    ):
        self.config = config or create_st_paper_config()

        # Hard safety enforcement
        if self.config.live_trading_authorized:
            raise PermissionError(
                "SAFETY VIOLATION: live_trading_authorized must remain False in paper mode."
            )
        self.config.live_trading_authorized = False
        self.config.mode = TradingMode.PAPER

        self.db = db or DatabaseManager(self.config.db_path)
        self.client = DeltaExchangeClient(self.config)
        self.risk_manager = RiskManager(self.config, db=self.db)

        # Stateful incremental indicators
        self._st_values: List[float] = []          # running supertrend history
        self._close_values: List[float] = []        # running close history (for EMA seed)
        self._high_values: List[float] = []
        self._low_values: List[float] = []
        self._prev_st_trend: Optional[int] = None   # +1 or -1
        self._ema_val: float = 0.0
        self._ema_initialized: bool = False
        self._warmup_bars: int = max(self.config.supertrend_length * 3, 60)  # need enough for ST warm-up

        # Signal generator (configured EMA method, default Method C + follow active trend when flat)
        self.signal_gen = SignalGenerator(ema_method=self.config.ema_method, follow_active_trend=True)

        # Thread lock
        self._lock = threading.RLock()

        # Account state (persisted)
        self.current_capital: float = self.config.initial_capital
        self.paper_start_ts: int = int(time.time())
        self.last_processed_5m_ts: int = 0
        self.signals_generated: int = 0
        self.signals_accepted: int = 0
        self.signals_rejected: int = 0
        self.missed_entries: int = 0
        self.total_slippage_usdt: float = 0.0
        self.total_spread_usdt: float = 0.0
        self.consecutive_losses: int = 0

        # Position state
        self.position: Optional[Dict[str, Any]] = None
        self.current_position_side: PositionSide = PositionSide.NONE

        # Live market state
        self.live_price: float = 0.0
        self.mark_price: float = 0.0
        self.best_bid: float = 0.0
        self.best_ask: float = 0.0
        self.live_funding_rate: float = self.config.est_funding_fee_8h
        self.last_market_update_ts: int = 0
        self.product_spec: Dict[str, Any] = {}
        self.latest_indicators: Dict[str, Any] = {}
        self.latest_signal: Dict[str, Any] = {
            "action": "HOLD", "reason": "Initializing", "timestamp": 0
        }

        # WS state
        self.use_websocket = use_websocket
        self.ws_feed: Optional[DeltaWebSocketFeed] = None
        self.is_running: bool = False
        self.poll_thread: Optional[threading.Thread] = None
        self.poll_interval: int = 15

        # Restore persisted state
        self._restore_state()

    # -------------------------------------------------------------------
    # State persistence helpers
    # -------------------------------------------------------------------
    def _restore_state(self):
        """Reload account & position state from SQLite after restart."""
        acc = self.db.load_st_account_state()
        if acc:
            self.current_capital = float(acc.get("current_capital", self.config.initial_capital))
            self.paper_start_ts = int(acc.get("paper_start_ts", self.paper_start_ts))
            self.last_processed_5m_ts = int(acc.get("last_processed_5m_ts", 0))
            self.signals_generated = int(acc.get("signals_generated", 0))
            self.signals_accepted = int(acc.get("signals_accepted", 0))
            self.signals_rejected = int(acc.get("signals_rejected", 0))
            self.missed_entries = int(acc.get("missed_entries", 0))
            self.total_slippage_usdt = float(acc.get("total_slippage_usdt", 0.0))
            self.total_spread_usdt = float(acc.get("total_spread_usdt", 0.0))
            self.consecutive_losses = int(acc.get("consecutive_losses", 0))
            logger.info(
                f"Restored ST account state: Capital={self.current_capital:.2f} USDT, "
                f"Last5mTS={self.last_processed_5m_ts}"
            )
        else:
            self._persist_account_state()

        pos = self.db.load_st_active_position()
        if pos:
            self.position = pos
            self.current_position_side = PositionSide(pos["side"])
            logger.info(
                f"Restored open ST position: {pos['side']} {pos['contracts']} contracts "
                f"@ {pos['entry_price']:.2f}"
            )

    def _persist_account_state(self):
        self.db.save_st_account_state({
            "current_capital": round(self.current_capital, 4),
            "paper_start_ts": self.paper_start_ts,
            "last_processed_5m_ts": self.last_processed_5m_ts,
            "signals_generated": self.signals_generated,
            "signals_accepted": self.signals_accepted,
            "signals_rejected": self.signals_rejected,
            "missed_entries": self.missed_entries,
            "total_slippage_usdt": round(self.total_slippage_usdt, 4),
            "total_spread_usdt": round(self.total_spread_usdt, 4),
            "consecutive_losses": self.consecutive_losses
        })

    def _persist_position(self):
        if self.position:
            self.db.save_st_active_position(self.position)
        else:
            self.db.clear_st_active_position()

    # -------------------------------------------------------------------
    # Safety
    # -------------------------------------------------------------------
    def verify_live_safety(self):
        assert self.config.live_trading_authorized is False, \
            "live_trading_authorized MUST be False in paper mode"
        assert self.config.mode == TradingMode.PAPER, \
            "TradingMode MUST be PAPER"

    # -------------------------------------------------------------------
    # Indicator calculations
    # -------------------------------------------------------------------
    def _round_tick(self, price: float) -> float:
        t = self.config.tick_size
        return round(round(price / t) * t, 2)

    def _compute_st_and_ema(
        self, high: float, low: float, close: float
    ) -> Tuple[Optional[SuperTrendResult], Optional[EMAResult]]:
        """
        Incremental SuperTrend(10,3) + EMA9 on each completed candle.
        Returns (None, None) until enough bars are warmed up.
        Uses Wilder's RMA for ATR — matches TradingView default.
        """
        self._high_values.append(high)
        self._low_values.append(low)
        self._close_values.append(close)

        import pandas as pd
        from ..indicators.supertrend import calculate_supertrend
        from ..indicators.ema import calculate_ema

        n = len(self._close_values)
        if n < self._warmup_bars:
            return None, None

        df = pd.DataFrame({
            "high": self._high_values,
            "low": self._low_values,
            "close": self._close_values,
        })
        st_df = calculate_supertrend(
            df,
            length=self.config.supertrend_length,
            factor=self.config.supertrend_factor
        )
        # Last row is the current completed candle
        last = st_df.iloc[-1]
        prev = st_df.iloc[-2] if len(st_df) > 1 else last

        st_res = SuperTrendResult(
            trend=int(last["trend"]),
            supertrend=float(last["supertrend"]),
            upper_band=float(last["upper_band"]),
            lower_band=float(last["lower_band"]),
            atr=float(last["atr"]),
            is_reversal_to_green=bool(int(last["trend"]) == 1 and int(prev["trend"]) == -1),
            is_reversal_to_red=bool(int(last["trend"]) == -1 and int(prev["trend"]) == 1)
        )

        ema_df = calculate_ema(df, period=self.config.ema_period)
        ema_col = f"ema_{self.config.ema_period}"
        ema_val = float(ema_df[ema_col].iloc[-1])
        ema_prev = float(ema_df[ema_col].iloc[-2]) if len(ema_df) > 1 else ema_val
        slope = ema_val - ema_prev
        slope_pct = (slope / ema_prev * 100.0) if ema_prev > 0 else 0.0
        ema_res = EMAResult(
            ema=ema_val,
            prev_ema=ema_prev,
            slope=slope,
            slope_pct=slope_pct,
            is_price_above=(close > ema_val),
            is_price_below=(close < ema_val),
            is_slope_up=(slope > 0),
            is_slope_down=(slope < 0)
        )

        self.latest_indicators = {
            "close": close,
            "supertrend": st_res.supertrend,
            "supertrend_direction": "GREEN" if st_res.trend == 1 else "RED",
            "is_reversal_to_green": st_res.is_reversal_to_green,
            "is_reversal_to_red": st_res.is_reversal_to_red,
            "ema9": ema_val,
            "ema_slope": slope,
            "atr": st_res.atr,
        }

        # Keep rolling window bounded (avoid memory growth on long runs)
        window = self._warmup_bars + 50
        if len(self._close_values) > window:
            self._close_values = self._close_values[-window:]
            self._high_values = self._high_values[-window:]
            self._low_values = self._low_values[-window:]

        return st_res, ema_res

    # -------------------------------------------------------------------
    # Market data
    # -------------------------------------------------------------------
    def warm_up_indicators(self, days: int = 3, now_ts: Optional[int] = None) -> int:
        """
        Fetches completed 5m candles from Delta REST API and warms up indicators.
        Returns count of completed bars loaded.
        """
        self.verify_live_safety()
        now = now_ts or int(time.time())
        from_time = now - (days * 86400)

        try:
            self.product_spec = self.client.get_product(self.config.symbol)
        except Exception as e:
            logger.warning(f"Could not fetch product spec: {e}")

        url = (
            f"{self.config.api_base_url}/v2/chart/history"
            f"?symbol={self.config.symbol}&resolution=5&from={from_time}&to={now}"
        )
        completed_count = 0
        try:
            res = requests.get(url, timeout=15)
            if res.status_code == 200:
                data = res.json().get("result", {})
                bars = sorted(
                    zip(
                        data.get("t", []), data.get("o", []),
                        data.get("h", []), data.get("l", []),
                        data.get("c", []), data.get("v", [])
                    ),
                    key=lambda x: x[0]
                )
                for t_open, o, h, l, c, v in bars:
                    t_open = int(t_open)
                    # Zero lookahead: only completed 5m bars
                    if t_open + FIVE_MIN_SEC > now:
                        continue
                    self._high_values.append(float(h))
                    self._low_values.append(float(l))
                    self._close_values.append(float(c))
                    self.live_price = float(c)
                    completed_count += 1

                # Anchor: set last_processed_5m_ts to most recent completed bar
                if completed_count > 0 and self.last_processed_5m_ts == 0:
                    last_ts = max(int(b[0]) for b in bars if int(b[0]) + FIVE_MIN_SEC <= now)
                    self.last_processed_5m_ts = last_ts
                    self._persist_account_state()

                # Compute initial indicators from loaded history
                if len(self._close_values) >= self._warmup_bars:
                    import pandas as pd
                    from ..indicators.supertrend import calculate_supertrend
                    from ..indicators.ema import calculate_ema
                    df = pd.DataFrame({
                        "high": self._high_values,
                        "low": self._low_values,
                        "close": self._close_values,
                    })
                    st_df = calculate_supertrend(df, length=self.config.supertrend_length, factor=self.config.supertrend_factor)
                    ema_df = calculate_ema(df, period=self.config.ema_period)
                    ema_col = f"ema_{self.config.ema_period}"
                    last = st_df.iloc[-1]
                    self.latest_indicators = {
                        "close": float(last["close"]) if "close" in last else self._close_values[-1],
                        "supertrend": float(last["supertrend"]),
                        "supertrend_direction": "GREEN" if int(last["trend"]) == 1 else "RED",
                        "is_reversal_to_green": False,
                        "is_reversal_to_red": False,
                        "ema9": float(ema_df[ema_col].iloc[-1]),
                        "ema_slope": float(ema_df[ema_col].iloc[-1]) - float(ema_df[ema_col].iloc[-2]),
                        "atr": float(last["atr"]),
                    }

                logger.info(
                    f"ST Warmup: {completed_count} completed 5m bars loaded. "
                    f"Anchor={self.last_processed_5m_ts}. "
                    f"Indicators ready: {len(self._close_values) >= self._warmup_bars}"
                )
        except Exception as e:
            logger.error(f"ST Warmup failed: {e}")
        return completed_count

    def fetch_live_ticker_rest(self) -> Optional[Dict[str, Any]]:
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
                info = {
                    "mark_price": mark_p,
                    "best_bid": bid,
                    "best_ask": ask,
                    "funding_rate": (float(fr) / 100.0) if fr is not None else self.config.est_funding_fee_8h,
                    "timestamp": int(time.time())
                }
                self.on_ticker_update(info)
                return info
        except Exception as e:
            logger.debug(f"REST ticker fetch failed: {e}")
        return None

    def on_ticker_update(self, ticker: Dict[str, Any]):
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
                self._monitor_position_tick(price, ts)

    # -------------------------------------------------------------------
    # Position monitoring
    # -------------------------------------------------------------------
    def _calculate_unrealized_pnl(self, price: float) -> float:
        if not self.position:
            return 0.0
        btc = float(self.position["btc_size"])
        entry = float(self.position["entry_price"])
        if self.position["side"] == PositionSide.LONG.value:
            return btc * (price - entry)
        return btc * (entry - price)

    def _process_funding_if_due(self, now_ts: int):
        if not self.position:
            return
        last_f_ts = int(self.position["last_funding_ts"])
        elapsed = now_ts - last_f_ts
        if elapsed < EIGHT_HOURS_SEC:
            return
        periods = elapsed // EIGHT_HOURS_SEC
        notional = float(self.position["btc_size"]) * (self.mark_price or float(self.position["entry_price"]))
        f_rate = max(abs(self.live_funding_rate), self.config.est_funding_fee_8h)
        funding_fee = round(notional * f_rate * periods, 4)
        self.current_capital -= funding_fee
        self.position["accumulated_funding"] = round(
            float(self.position.get("accumulated_funding", 0.0)) + funding_fee, 4
        )
        self.position["last_funding_ts"] = last_f_ts + (periods * EIGHT_HOURS_SEC)
        self._persist_position()
        self._persist_account_state()
        self.db.log_event("INFO", "FUNDING", f"ST: Applied {periods}x 8h funding: -{funding_fee:.4f} USDT")

    def _monitor_position_tick(self, price: float, ts: int):
        if not self.position:
            return
        self._process_funding_if_due(ts)
        if not self.position:
            return
        # Check daily loss / drawdown circuit breakers
        unrealized = self._calculate_unrealized_pnl(price)
        breaker = self.risk_manager.update_equity_and_check_drawdown(
            self.current_capital, unrealized, ts
        )
        if breaker and self.config.close_on_circuit_breaker:
            self._execute_simulated_close(
                signal_price=price,
                timestamp=ts,
                reason=f"Emergency Close: {self.risk_manager.circuit_breaker_reason}"
            )

    # -------------------------------------------------------------------
    # Simulated order execution
    # -------------------------------------------------------------------
    def _simulate_order_fill(
        self,
        is_buy: bool,
        signal_price: float,
        requested_contracts: int,
        signal_ts: int,
        candle_ts: int,
        side_str: str,
        action: str,
        fill_fraction: float = 1.0
    ) -> Dict[str, Any]:
        self.verify_live_safety()
        order_ts = int(time.time())
        filled = max(1, int(requested_contracts * fill_fraction)) if fill_fraction > 0 and requested_contracts > 0 else 0

        bid = self.best_bid if self.best_bid > 0 else signal_price
        ask = self.best_ask if self.best_ask > 0 else signal_price
        base_exec = max(ask, signal_price) if is_buy else min(bid, signal_price)
        raw_fill = base_exec * (1.0 + self.config.slippage_pct) if is_buy else base_exec * (1.0 - self.config.slippage_pct)
        fill_price = self._round_tick(raw_fill)
        fill_ts = int(time.time())
        delay_ms = max(15, (fill_ts - order_ts) * 1000 + 25)

        btc = filled * self.risk_manager.contract_value
        spread_half = abs((ask - bid) / 2.0)
        spread_cost = round(btc * spread_half, 4)
        slippage_cost = round(btc * abs(fill_price - (ask if is_buy else bid)), 4)
        notional = btc * fill_price
        fee_usdt = round(notional * self.config.taker_fee_rate, 4)
        status = "FILLED" if filled == requested_contracts else ("PARTIAL" if filled > 0 else "REJECTED")
        order_id = f"ST-ORD-{uuid.uuid4().hex[:10].upper()}"

        rec = {
            "order_id": order_id,
            "signal_timestamp": signal_ts,
            "order_timestamp": order_ts,
            "fill_timestamp": fill_ts,
            "candle_timestamp": candle_ts,
            "side": side_str,
            "action": action,
            "requested_contracts": requested_contracts,
            "filled_contracts": filled,
            "signal_price": round(signal_price, 2),
            "best_bid": round(bid, 2),
            "best_ask": round(ask, 2),
            "fill_price": fill_price,
            "execution_delay_ms": delay_ms,
            "spread_cost_usdt": spread_cost,
            "slippage_cost_usdt": slippage_cost,
            "fee_usdt": fee_usdt,
            "discrepancy_usdt": round(fill_price - signal_price, 2),
            "status": status,
            "reason": f"{action} simulated ({status})"
        }
        self.db.record_st_order(rec)
        return rec

    def _execute_simulated_open(
        self,
        side: PositionSide,
        signal_price: float,
        signal_ts: int,
        candle_ts: int
    ) -> Tuple[bool, str]:
        self.verify_live_safety()

        # Check circuit breaker active
        if self.risk_manager.circuit_breaker_active:
            self.signals_rejected += 1
            self._persist_account_state()
            return False, f"REJECTED: Circuit breaker active — {self.risk_manager.circuit_breaker_reason}"

        # Check consecutive loss limit
        if self.consecutive_losses >= self.config.max_consecutive_losses:
            self.signals_rejected += 1
            self._persist_account_state()
            return False, f"REJECTED: Consecutive losses limit ({self.config.max_consecutive_losses}) reached"

        # 70% margin allocation — position size based on margin, not risk per trade ATR stop
        available_margin = self.current_capital * self.config.margin_allocation_pct
        notional_target = available_margin * self.config.leverage
        btc_target = notional_target / signal_price
        contracts = max(1, int(btc_target / self.risk_manager.contract_value))

        is_buy = (side == PositionSide.LONG)
        ord_res = self._simulate_order_fill(
            is_buy=is_buy,
            signal_price=signal_price,
            requested_contracts=contracts,
            signal_ts=signal_ts,
            candle_ts=candle_ts,
            side_str=side.value,
            action=f"OPEN_{side.value}"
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

        self.position = {
            "side": side.value,
            "entry_price": fill_p,
            "contracts": filled,
            "btc_size": btc_size,
            "margin_used": margin_used,
            "notional_exposure": notional,
            "leverage": self.config.leverage,
            "liquidation_price": round(liq_p, 2),
            "entry_timestamp": ord_res["fill_timestamp"],
            "last_funding_ts": ord_res["fill_timestamp"],
            "accumulated_funding": 0.0,
            "entry_fee": ord_res["fee_usdt"],
            "entry_slippage": ord_res["slippage_cost_usdt"],
            "entry_spread": ord_res["spread_cost_usdt"],
            "signal_timestamp": signal_ts,
            "fill_timestamp": ord_res["fill_timestamp"],
        }
        self.current_position_side = side
        self.signals_accepted += 1
        self.total_slippage_usdt += ord_res["slippage_cost_usdt"]
        self.total_spread_usdt += ord_res["spread_cost_usdt"]
        self._persist_position()
        self._persist_account_state()

        msg = (
            f"OPEN {side.value} {filled} contracts ({btc_size} BTC) @ {fill_p:.2f} "
            f"[margin={margin_used:.2f} USDT, lev={self.config.leverage}x, liq={liq_p:.2f}]"
        )
        self.db.log_event("INFO", "ST_PAPER", msg)
        logger.info(msg)
        return True, msg

    def _execute_simulated_close(
        self,
        signal_price: float,
        timestamp: int,
        reason: str
    ) -> Optional[Dict[str, Any]]:
        if not self.position:
            return None

        pos = self.position
        side_str = pos["side"]
        is_buy_to_close = (side_str == PositionSide.SHORT.value)

        ord_res = self._simulate_order_fill(
            is_buy=is_buy_to_close,
            signal_price=signal_price,
            requested_contracts=int(pos["contracts"]),
            signal_ts=timestamp,
            candle_ts=self.last_processed_5m_ts,
            side_str=side_str,
            action=f"CLOSE_{side_str}"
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

        # Pro-rated funding for partial 8h periods
        elapsed_rem = max(0, timestamp - int(pos["last_funding_ts"]))
        if elapsed_rem > 0:
            notional_rem = btc * entry_p
            f_rate = max(abs(self.live_funding_rate), self.config.est_funding_fee_8h)
            pro_rata = notional_rem * f_rate * (elapsed_rem / EIGHT_HOURS_SEC)
            self.current_capital -= pro_rata
            funding_fee += pro_rata

        net_pnl = gross_pnl - entry_fee - exit_fee - funding_fee
        self.current_capital += (gross_pnl - entry_fee - exit_fee)

        self.total_slippage_usdt += ord_res["slippage_cost_usdt"]
        self.total_spread_usdt += ord_res["spread_cost_usdt"]

        # Update consecutive loss counter
        if net_pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        margin_used = float(pos["margin_used"])
        ret_pct = round((net_pnl / margin_used) * 100.0, 2) if margin_used > 0 else 0.0

        trade_id = f"ST-TRD-{int(time.time())}-{uuid.uuid4().hex[:4].upper()}"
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
            "slippage_cost": round(float(pos.get("entry_slippage", 0.0)) + ord_res["slippage_cost_usdt"], 4),
            "spread_cost": round(float(pos.get("entry_spread", 0.0)) + ord_res["spread_cost_usdt"], 4),
            "net_pnl": round(net_pnl, 4),
            "return_pct": ret_pct,
            "exit_reason": reason,
            "liquidation_price": float(pos["liquidation_price"]),
            "signal_timestamp": int(pos.get("signal_timestamp", pos["entry_timestamp"])),
        }

        self.db.record_st_trade(trade_rec)
        self.risk_manager.record_trade_result(net_pnl, self.current_capital, timestamp)
        self.position = None
        self.current_position_side = PositionSide.NONE
        self._persist_position()
        self._persist_account_state()

        msg = f"CLOSE {side_str} @ {exit_p:.2f} | Net PnL: {net_pnl:+.2f} USDT | {reason}"
        self.db.log_event("INFO", "ST_PAPER", msg)
        logger.info(msg)
        return trade_rec

    # -------------------------------------------------------------------
    # Core candle processing  (Section 3–5 logic)
    # -------------------------------------------------------------------
    def on_completed_5m_candle(
        self,
        candle_open_ts: int,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float
    ) -> Dict[str, Any]:
        """
        Called on each newly completed 5m candle.
        Implements Master Prompt Sections 3–5 logic exactly:
          - Duplicate prevention
          - Indicator update (zero lookahead)
          - Signal evaluation
          - Exit / Reversal / Entry execution
        """
        with self._lock:
            self.verify_live_safety()

            # 1. Duplicate prevention (Section 8)
            if candle_open_ts <= self.last_processed_5m_ts:
                return {"processed": False, "reason": "Duplicate 5m candle ignored"}

            eval_ts = candle_open_ts + FIVE_MIN_SEC
            self.live_price = close

            # 2. Update indicators on completed candle (zero lookahead)
            st_res, ema_res = self._compute_st_and_ema(high, low, close)

            if st_res is None or ema_res is None:
                # Still warming up
                self.last_processed_5m_ts = candle_open_ts
                self._persist_account_state()
                return {"processed": True, "reason": "Warmup — indicators not ready yet"}

            # 3. Check circuit breakers with floating P&L
            unrealized = self._calculate_unrealized_pnl(close)
            breaker = self.risk_manager.update_equity_and_check_drawdown(
                self.current_capital, unrealized, eval_ts
            )
            if breaker and self.position and self.config.close_on_circuit_breaker:
                self._execute_simulated_close(
                    signal_price=close,
                    timestamp=eval_ts,
                    reason=f"Emergency Close: {self.risk_manager.circuit_breaker_reason}"
                )

            # 4. Apply 8h funding if due
            if self.position:
                self._process_funding_if_due(eval_ts)

            # 5. Generate signal (Sections 3–5)
            sig = self.signal_gen.evaluate(
                candle_timestamp=candle_open_ts,
                close=close,
                st_res=st_res,
                ema_res=ema_res,
                current_position=self.current_position_side
            )

            self.signals_generated += 1
            self.latest_signal = {
                "action": sig.action,
                "signal_type": sig.signal_type.value,
                "reason": sig.reason,
                "timestamp": candle_open_ts,
                "price": close,
                "supertrend_direction": sig.supertrend_direction,
                "ema_confirmed": sig.ema_confirmed
            }

            # 6. Execute action based on signal
            result = self._execute_signal(sig, close, eval_ts, candle_open_ts)

            # 7. Record signal
            self.db.record_st_signal({
                "candle_ts": candle_open_ts,
                "signal_type": sig.signal_type.value,
                "action": sig.action,
                "price": close,
                "supertrend": st_res.supertrend,
                "supertrend_direction": sig.supertrend_direction,
                "ema9": ema_res.ema,
                "ema_confirmed": sig.ema_confirmed,
                "reason": sig.reason,
                "result": result
            })

            self.last_processed_5m_ts = candle_open_ts
            self._persist_account_state()

            return {
                "processed": True,
                "signal": sig.signal_type.value,
                "action": sig.action,
                "reason": sig.reason,
                "result": result
            }

    def _execute_signal(
        self,
        sig: TradingSignal,
        close: float,
        eval_ts: int,
        candle_ts: int
    ) -> str:
        """Execute the trade action implied by the signal."""

        if sig.signal_type in (SignalType.REVERSE_TO_LONG, SignalType.REVERSE_TO_SHORT):
            # Close existing position, then open opposite
            close_side = "SHORT" if sig.signal_type == SignalType.REVERSE_TO_LONG else "LONG"
            reason_close = f"SuperTrend reversal — close {close_side}"
            self._execute_simulated_close(signal_price=close, timestamp=eval_ts, reason=reason_close)

            new_side = PositionSide.LONG if sig.signal_type == SignalType.REVERSE_TO_LONG else PositionSide.SHORT
            ok, msg = self._execute_simulated_open(new_side, close, eval_ts, candle_ts)
            return f"REVERSED to {new_side.value}: {msg}" if ok else f"REVERSED to CASH: {msg}"

        elif sig.signal_type in (SignalType.EXIT_LONG, SignalType.EXIT_SHORT):
            side_str = "LONG" if sig.signal_type == SignalType.EXIT_LONG else "SHORT"
            self._execute_simulated_close(
                signal_price=close, timestamp=eval_ts,
                reason=f"SuperTrend reversal — {side_str} closed; EMA filter rejected reversal"
            )
            return "CLOSED to CASH (EMA filter blocked reversal)"

        elif sig.signal_type == SignalType.BUY_LONG:
            ok, msg = self._execute_simulated_open(PositionSide.LONG, close, eval_ts, candle_ts)
            return f"OPEN LONG: {msg}" if ok else f"LONG rejected: {msg}"

        elif sig.signal_type == SignalType.SELL_SHORT:
            ok, msg = self._execute_simulated_open(PositionSide.SHORT, close, eval_ts, candle_ts)
            return f"OPEN SHORT: {msg}" if ok else f"SHORT rejected: {msg}"

        return "HOLD"

    # -------------------------------------------------------------------
    # State snapshot for dashboard
    # -------------------------------------------------------------------
    def get_state_snapshot(self) -> Dict[str, Any]:
        self.verify_live_safety()
        total_eq = self.current_capital
        if self.position and self.live_price:
            total_eq += self._calculate_unrealized_pnl(self.live_price)

        days_elapsed = (int(time.time()) - self.paper_start_ts) / 86400.0

        return {
            "invariant": {
                "live_trading_authorized": False,
                "mode": "PAPER"
            },
            "account": {
                "initial_capital": self.config.initial_capital,
                "current_capital": round(self.current_capital, 2),
                "total_equity": round(total_eq, 2),
                "unrealized_pnl": round(self._calculate_unrealized_pnl(self.live_price), 2) if self.live_price else 0.0,
                "peak_equity": round(self.risk_manager.peak_equity, 2),
                "drawdown_pct": round(max(0.0, (self.risk_manager.peak_equity - total_eq) / self.risk_manager.peak_equity * 100.0), 2) if self.risk_manager.peak_equity > 0 else 0.0,
                "daily_loss_limit_pct": self.config.max_daily_loss_pct * 100,
                "portfolio_dd_limit_pct": self.config.max_total_drawdown_pct * 100,
                "circuit_breaker_active": self.risk_manager.circuit_breaker_active,
                "circuit_breaker_reason": self.risk_manager.circuit_breaker_reason,
                "consecutive_losses": self.consecutive_losses,
            },
            "market": {
                "symbol": self.config.symbol,
                "timeframe": "5m",
                "live_price": round(self.live_price, 2),
                "mark_price": round(self.mark_price, 2),
                "best_bid": round(self.best_bid, 2),
                "best_ask": round(self.best_ask, 2),
                "funding_rate": self.live_funding_rate,
                "indicators": self.latest_indicators,
                "ws_connected": bool(self.ws_feed.connected) if self.ws_feed else False,
            },
            "position": self.position,
            "signals_summary": {
                "generated": self.signals_generated,
                "accepted": self.signals_accepted,
                "rejected": self.signals_rejected,
                "missed_entries": self.missed_entries,
                "latest": self.latest_signal,
            },
            "config": {
                "supertrend_length": self.config.supertrend_length,
                "supertrend_factor": self.config.supertrend_factor,
                "ema_period": self.config.ema_period,
                "ema_method": self.config.ema_method.value,
                "leverage": self.config.leverage,
                "margin_allocation_pct": self.config.margin_allocation_pct * 100,
                "max_daily_loss_pct": self.config.max_daily_loss_pct * 100,
                "max_consecutive_losses": self.config.max_consecutive_losses,
            },
            "progress": {
                "days_elapsed": round(days_elapsed, 2),
                "start_ts": self.paper_start_ts,
                "status": "PAPER_TRADING",
            },
            "execution_costs": {
                "total_slippage_usdt": round(self.total_slippage_usdt, 4),
                "total_spread_usdt": round(self.total_spread_usdt, 4),
            }
        }

    # -------------------------------------------------------------------
    # Start / Stop
    # -------------------------------------------------------------------
    def start(self):
        """Start paper trading: warm up indicators, connect WS, begin poll loop."""
        self.verify_live_safety()
        logger.info("ST Paper Trader: Starting up...")
        self.warm_up_indicators(days=3)
        self.fetch_live_ticker_rest()
        self.is_running = True

        if self.use_websocket:
            self.ws_feed = DeltaWebSocketFeed(
                symbol=self.config.symbol,
                ws_url=self.config.ws_base_url,
                candle_channel="candlestick_5m",
                on_ticker_update=self.on_ticker_update
            )
            self.ws_feed.start()

        self.poll_thread = threading.Thread(target=self._poll_loop, daemon=True, name="ST-Poll")
        self.poll_thread.start()
        logger.info("ST Paper Trader: Running. Waiting for completed 5m candles...")

    def stop(self):
        self.is_running = False
        if self.ws_feed:
            self.ws_feed.stop()
        logger.info("ST Paper Trader: Stopped.")

    def _poll_loop(self):
        """
        Polling loop: every poll_interval seconds, checks for newly completed 5m candles
        from Delta REST API and routes them to on_completed_5m_candle.
        Also refreshes live ticker via REST as fallback.
        """
        while self.is_running:
            try:
                self.fetch_live_ticker_rest()
                self._check_for_new_candles()
            except Exception as e:
                logger.error(f"ST poll loop error: {e}")
            time.sleep(self.poll_interval)

    def _check_for_new_candles(self):
        """Fetches recent 5m candles and processes any completed ones not yet seen."""
        now = int(time.time())
        from_time = now - (2 * 3600)  # Last 2h of candles
        url = (
            f"{self.config.api_base_url}/v2/chart/history"
            f"?symbol={self.config.symbol}&resolution=5&from={from_time}&to={now}"
        )
        try:
            res = requests.get(url, timeout=10)
            if res.status_code != 200:
                return
            data = res.json().get("result", {})
            bars = sorted(
                zip(data.get("t", []), data.get("o", []),
                    data.get("h", []), data.get("l", []),
                    data.get("c", []), data.get("v", [])),
                key=lambda x: x[0]
            )
            for t_open, o, h, l, c, v in bars:
                t_open = int(t_open)
                # Only completed candles
                if t_open + FIVE_MIN_SEC > now:
                    continue
                if t_open <= self.last_processed_5m_ts:
                    continue
                self.on_completed_5m_candle(
                    candle_open_ts=t_open,
                    open_p=float(o),
                    high=float(h),
                    low=float(l),
                    close=float(c),
                    volume=float(v)
                )
        except Exception as e:
            logger.error(f"ST candle fetch error: {e}")
