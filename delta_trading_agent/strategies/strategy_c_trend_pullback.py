"""
Strategy C: 1H Trend Pullback Module (Phase 5).
Features:
- Higher Timeframe (4H) EMA 50 / EMA 200 trend alignment (strictly zero lookahead on completed 4H blocks).
- 1H EMA 20 / EMA 50 trend alignment & pullback conditions.
- Entry confirmation on completed 1H candles.
- ATR-based protective stop-loss and trailing exit (plus 1H EMA 50 structural exit).
- Supports COMBINED, LONG_ONLY, and SHORT_ONLY modes.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from ..config.settings import PositionSide
from ..indicators.ema import StatefulEMA
from ..indicators.htf_trend import StatefulHTFTrend
from ..indicators.atr import StatefulATR
from .base_strategy import BaseStrategyEngine, StrategyTrade


class StrategyCTrendPullback(BaseStrategyEngine):
    def __init__(
        self,
        strategy_id: str = "STRAT_C_TREND_PULLBACK",
        htf_fast: int = 50,
        htf_slow: int = 200,
        ema_fast: int = 20,
        ema_slow: int = 50,
        atr_period: int = 14,
        atr_mult: float = 2.0,
        direction_mode: str = "COMBINED",
        initial_capital: float = 10000.0,
        margin_allocation_pct: float = 0.10,
        leverage: float = 5.0,
        max_daily_loss_pct: float = 0.02,
        max_total_drawdown_pct: float = 0.15,
        max_risk_per_trade_pct: float = 0.005,
        taker_fee_rate: float = 0.0005,
        slippage_pct: float = 0.0002,
        est_funding_fee_8h: float = 0.0001,
        is_end_ts: int = 0,
        val_end_ts: int = 0
    ):
        super().__init__(
            strategy_id=strategy_id,
            initial_capital=initial_capital,
            margin_allocation_pct=margin_allocation_pct,
            leverage=leverage,
            max_daily_loss_pct=max_daily_loss_pct,
            max_total_drawdown_pct=max_total_drawdown_pct,
            max_risk_per_trade_pct=max_risk_per_trade_pct,
            taker_fee_rate=taker_fee_rate,
            slippage_pct=slippage_pct,
            est_funding_fee_8h=est_funding_fee_8h,
            direction_mode=direction_mode,
            is_end_ts=is_end_ts,
            val_end_ts=val_end_ts
        )
        self.htf_fast = htf_fast
        self.htf_slow = htf_slow
        self.ema_fast_period = ema_fast
        self.ema_slow_period = ema_slow
        self.atr_period = atr_period
        self.atr_mult = atr_mult

        self.htf_trend = StatefulHTFTrend(fast_period=htf_fast, slow_period=htf_slow)
        self.ema_fast = StatefulEMA(period=ema_fast)
        self.ema_slow = StatefulEMA(period=ema_slow)
        self.atr = StatefulATR(period=atr_period)

    def run(self, df_1h: pd.DataFrame) -> Dict[str, Any]:
        for i, row in df_1h.iterrows():
            ts = int(row["timestamp"])
            open_p = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            # 1. Check Intrabar Liquidation on Existing Position
            if self.position.side != PositionSide.NONE:
                is_liq, is_near = self.check_intrabar_liquidation(high, low)
                if is_near:
                    self.near_liquidation_events += 1
                if is_liq:
                    self.liquidation_events += 1
                    self.close_position(
                        exit_price=self.position.liquidation_price,
                        exit_timestamp=ts,
                        exit_reason="Forced Liquidation – MMR Breached",
                        fee_rate=0.005,
                        apply_slippage=False
                    )

            # 2. Check Intrabar Trailing Stop-Loss on Existing Position
            if self.position.side != PositionSide.NONE:
                if self.position.side == PositionSide.LONG and low <= self.position.trailing_stop_price:
                    exit_p = min(open_p, self.position.trailing_stop_price)
                    self.close_position(
                        exit_price=exit_p,
                        exit_timestamp=ts,
                        exit_reason="Trailing Stop Breached",
                        apply_slippage=True
                    )
                elif self.position.side == PositionSide.SHORT and high >= self.position.trailing_stop_price:
                    exit_p = max(open_p, self.position.trailing_stop_price)
                    self.close_position(
                        exit_price=exit_p,
                        exit_timestamp=ts,
                        exit_reason="Trailing Stop Breached",
                        apply_slippage=True
                    )

            # 3. Update Indicators on Completed Candle (Zero Lookahead)
            htf_res = self.htf_trend.update(ts, open_p, high, low, close)
            ema_f_res = self.ema_fast.update(close)
            ema_s_res = self.ema_slow.update(close)
            atr_res = self.atr.update(high, low, close)

            # 4. Check Circuit Breakers & Floating Loss
            breaker_tripped = self.update_equity_and_breakers(ts, close, high, low)
            if breaker_tripped and self.position.side != PositionSide.NONE:
                self.close_position(
                    exit_price=close,
                    exit_timestamp=ts,
                    exit_reason=f"Emergency Close: {self.circuit_breaker_reason}",
                    apply_slippage=True
                )

            # 5. Position Management / Trailing Exit & Structural EMA 50 Exit
            if self.position.side != PositionSide.NONE and ema_s_res is not None and atr_res is not None:
                atr_val = atr_res.atr
                ema50 = ema_s_res.ema

                # Structural breakdown exit
                if self.position.side == PositionSide.LONG and close < ema50:
                    self.close_position(
                        exit_price=close,
                        exit_timestamp=ts,
                        exit_reason="Structural Exit: Close < 1H EMA 50",
                        apply_slippage=True
                    )
                elif self.position.side == PositionSide.SHORT and close > ema50:
                    self.close_position(
                        exit_price=close,
                        exit_timestamp=ts,
                        exit_reason="Structural Exit: Close > 1H EMA 50",
                        apply_slippage=True
                    )
                # Trailing stop ratchet
                elif self.position.side == PositionSide.LONG:
                    new_trail = close - (self.atr_mult * atr_val)
                    if new_trail > self.position.trailing_stop_price:
                        self.position.trailing_stop_price = round(new_trail, 2)
                elif self.position.side == PositionSide.SHORT:
                    new_trail = close + (self.atr_mult * atr_val)
                    if new_trail < self.position.trailing_stop_price:
                        self.position.trailing_stop_price = round(new_trail, 2)

            # 6. Evaluate New Entries (Only when Flat)
            if self.position.side == PositionSide.NONE and htf_res is not None and ema_f_res is not None and ema_s_res is not None and atr_res is not None:
                if not self.circuit_breaker_active:
                    ema20 = ema_f_res.ema
                    ema50 = ema_s_res.ema
                    atr_val = atr_res.atr
                    sl_dist = self.atr_mult * atr_val

                    # Long Pullback Condition:
                    # 1. 4H Trend Bullish (4H EMA 50 > 4H EMA 200)
                    # 2. 1H Trend Bullish (1H EMA 20 > 1H EMA 50)
                    # 3. Pullback: Low <= 1H EMA 20 AND Low >= 1H EMA 50 * 0.99
                    # 4. Confirmation: Close > 1H EMA 20
                    is_long_pullback = (
                        htf_res.is_bullish and
                        (ema20 > ema50) and
                        (low <= ema20) and
                        (low >= ema50 * 0.99) and
                        (close > ema20)
                    )

                    # Short Pullback Condition:
                    # 1. 4H Trend Bearish (4H EMA 50 < 4H EMA 200)
                    # 2. 1H Trend Bearish (1H EMA 20 < 1H EMA 50)
                    # 3. Pullback: High >= 1H EMA 20 AND High <= 1H EMA 50 * 1.01
                    # 4. Confirmation: Close < 1H EMA 20
                    is_short_pullback = (
                        htf_res.is_bearish and
                        (ema20 < ema50) and
                        (high >= ema20) and
                        (high <= ema50 * 1.01) and
                        (close < ema20)
                    )

                    if is_long_pullback and self.direction_mode in ("COMBINED", "LONG_ONLY"):
                        sl_price = close - sl_dist
                        allowed, contracts, margin_req, notional, risk_dollars, reason = self.calculate_position_size(close, sl_dist)
                        if allowed:
                            self.open_position(
                                side=PositionSide.LONG,
                                price=close,
                                timestamp=ts,
                                contracts=contracts,
                                margin_req=margin_req,
                                notional=notional,
                                sl_price=sl_price,
                                risk_dollars=risk_dollars
                            )

                    elif is_short_pullback and self.direction_mode in ("COMBINED", "SHORT_ONLY"):
                        sl_price = close + sl_dist
                        allowed, contracts, margin_req, notional, risk_dollars, reason = self.calculate_position_size(close, sl_dist)
                        if allowed:
                            self.open_position(
                                side=PositionSide.SHORT,
                                price=close,
                                timestamp=ts,
                                contracts=contracts,
                                margin_req=margin_req,
                                notional=notional,
                                sl_price=sl_price,
                                risk_dollars=risk_dollars
                            )

            # 7. Record Equity Curve Snapshot
            unrealized = self.position.unrealized_pnl if self.position.side != PositionSide.NONE else 0.0
            total_eq = self.current_capital + unrealized
            self.equity_curve.append({
                "timestamp": ts,
                "price": close,
                "capital": round(self.current_capital, 2),
                "unrealized_pnl": round(unrealized, 2),
                "total_equity": round(total_eq, 2),
                "position": self.position.side.value,
                "contracts": self.position.contracts,
                "htf_trend": htf_res.trend_direction if htf_res else None,
                "ema_20": round(ema_f_res.ema, 2) if ema_f_res else None,
                "ema_50": round(ema_s_res.ema, 2) if ema_s_res else None,
                "atr": round(atr_res.atr, 2) if atr_res else None,
                "trailing_stop": self.position.trailing_stop_price if self.position.side != PositionSide.NONE else None
            })

        # Final Liquidation at backtest end
        if self.position.side != PositionSide.NONE:
            last_row = df_1h.iloc[-1]
            self.close_position(
                exit_price=float(last_row["close"]),
                exit_timestamp=int(last_row["timestamp"]),
                exit_reason="End of Backtest Period – Final Liquidation",
                apply_slippage=True
            )

        return {
            "strategy_id": self.strategy_id,
            "trades": self.trades,
            "equity_curve": self.equity_curve,
            "final_capital": self.current_capital,
            "liquidation_events": self.liquidation_events,
            "near_liquidation_events": self.near_liquidation_events
        }
