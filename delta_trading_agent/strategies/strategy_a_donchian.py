"""
Strategy A: 4H Trend Breakout Module (Phase 5).
Features:
- Donchian Channel breakout (20-period and 55-period variants).
- Volume confirmation (Volume > Volume SMA 20).
- ATR-based stop-loss and Chandelier trailing exit.
- Supports COMBINED, LONG_ONLY, and SHORT_ONLY modes.
- Strict zero lookahead on completed 4-hour candles.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from ..config.settings import PositionSide
from ..indicators.donchian import StatefulDonchian
from ..indicators.volume_ma import StatefulVolumeMA
from ..indicators.atr import StatefulATR
from .base_strategy import BaseStrategyEngine, StrategyTrade


def resample_1h_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """
    Resamples strictly completed 1-hour candles into 4-hour candles.
    Crypto 4h bars: 00:00-03:59, 04:00-07:59, 08:00-11:59, 12:00-15:59, 16:00-19:59, 20:00-23:59 UTC.
    The bar closes at the end of hour 3, 7, 11, 15, 19, 23.
    """
    df = df_1h.copy()
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df.set_index("datetime", inplace=True)

    # 4h resample anchored at 00:00 UTC
    ohlc_dict = {
        "timestamp": "first",
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }
    df_4h = df.resample("4h", closed="left", label="left").agg(ohlc_dict).dropna().reset_index()
    # Add candle close timestamp (timestamp of last 1h bar in block)
    df_4h["close_timestamp"] = df_4h["timestamp"] + (3 * 3600)
    return df_4h


class StrategyADonchian(BaseStrategyEngine):
    def __init__(
        self,
        strategy_id: str = "STRAT_A_DONCHIAN_20",
        donchian_period: int = 20,
        volume_period: int = 20,
        volume_min_ratio: float = 1.0,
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
        self.donchian_period = donchian_period
        self.volume_period = volume_period
        self.volume_min_ratio = volume_min_ratio
        self.atr_period = atr_period
        self.atr_mult = atr_mult

        self.donchian = StatefulDonchian(period=donchian_period)
        self.vol_ma = StatefulVolumeMA(period=volume_period, min_ratio=volume_min_ratio)
        self.atr = StatefulATR(period=atr_period)

    def run(self, df_1h: pd.DataFrame) -> Dict[str, Any]:
        df_4h = resample_1h_to_4h(df_1h)

        for i, row in df_4h.iterrows():
            ts = int(row["close_timestamp"])  # Evaluation occurs on completed 4h candle
            open_p = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])
            volume = float(row["volume"])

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

            # 3. Update Indicators on Completed 4H Candle (Zero Lookahead)
            donch_res = self.donchian.update(high, low, close)
            vol_res = self.vol_ma.update(volume)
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

            # 5. Update Trailing Stop for Active Position on completed bar
            if self.position.side != PositionSide.NONE and atr_res is not None:
                atr_val = atr_res.atr
                if self.position.side == PositionSide.LONG:
                    new_trail = close - (self.atr_mult * atr_val)
                    if new_trail > self.position.trailing_stop_price:
                        self.position.trailing_stop_price = round(new_trail, 2)
                elif self.position.side == PositionSide.SHORT:
                    new_trail = close + (self.atr_mult * atr_val)
                    if new_trail < self.position.trailing_stop_price:
                        self.position.trailing_stop_price = round(new_trail, 2)

            # 6. Evaluate New Entries (Only when Flat)
            if self.position.side == PositionSide.NONE and donch_res is not None and vol_res is not None and atr_res is not None:
                if not self.circuit_breaker_active:
                    atr_val = atr_res.atr
                    sl_dist = self.atr_mult * atr_val

                    # Long Breakout
                    if donch_res.is_breakout_high and vol_res.is_confirmed:
                        if self.direction_mode in ("COMBINED", "LONG_ONLY"):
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

                    # Short Breakout
                    elif donch_res.is_breakout_low and vol_res.is_confirmed:
                        if self.direction_mode in ("COMBINED", "SHORT_ONLY"):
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
                "donchian_upper": donch_res.upper if donch_res else None,
                "donchian_lower": donch_res.lower if donch_res else None,
                "volume_confirmed": vol_res.is_confirmed if vol_res else None,
                "atr": round(atr_res.atr, 2) if atr_res else None,
                "trailing_stop": self.position.trailing_stop_price if self.position.side != PositionSide.NONE else None
            })

        # Final Liquidation at backtest end
        if self.position.side != PositionSide.NONE:
            last_row = df_4h.iloc[-1]
            self.close_position(
                exit_price=float(last_row["close"]),
                exit_timestamp=int(last_row["close_timestamp"]),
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
