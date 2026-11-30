"""
Strategy B: 1H Mean Reversion Module (Phase 5).
Features:
- Bollinger Bands (20-period, 2 standard deviations).
- RSI (14-period) confirmation.
- Sideways regime filter (ADX < 20 or Choppiness > 61.8) restricting entries strictly to non-trending conditions.
- Mean reversion target to Middle Band (SMA 20).
- ATR-based protective stop-loss capping trade risk at 0.5% equity.
- Supports COMBINED, LONG_ONLY, and SHORT_ONLY modes.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from ..config.settings import PositionSide
from ..indicators.bollinger import StatefulBollingerBands
from ..indicators.rsi import StatefulRSI
from ..indicators.adx import StatefulADX
from ..indicators.choppiness import StatefulChoppiness
from ..indicators.atr import StatefulATR
from .base_strategy import BaseStrategyEngine, StrategyTrade


class StrategyBMeanReversion(BaseStrategyEngine):
    def __init__(
        self,
        strategy_id: str = "STRAT_B_MEAN_REV",
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        regime_filter_mode: str = "ADX_OR_CHOP",  # "ADX_ONLY", "CHOP_ONLY", "ADX_OR_CHOP", "ADX_AND_CHOP"
        adx_threshold: float = 20.0,
        chop_threshold: float = 61.8,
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
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.regime_filter_mode = regime_filter_mode
        self.adx_threshold = adx_threshold
        self.chop_threshold = chop_threshold
        self.atr_period = atr_period
        self.atr_mult = atr_mult

        self.bb = StatefulBollingerBands(period=bb_period, num_std=bb_std)
        self.rsi = StatefulRSI(period=rsi_period, oversold_threshold=rsi_oversold, overbought_threshold=rsi_overbought)
        self.adx = StatefulADX(period=14, threshold=adx_threshold)
        self.chop = StatefulChoppiness(period=14, threshold=chop_threshold)
        self.atr = StatefulATR(period=atr_period)

    def is_sideways_regime(self, adx_val: Optional[float], chop_val: Optional[float]) -> bool:
        if self.regime_filter_mode == "ADX_ONLY":
            return (adx_val is not None) and (adx_val < self.adx_threshold)
        elif self.regime_filter_mode == "CHOP_ONLY":
            return (chop_val is not None) and (chop_val >= self.chop_threshold)
        elif self.regime_filter_mode == "ADX_AND_CHOP":
            return (adx_val is not None) and (chop_val is not None) and (adx_val < self.adx_threshold) and (chop_val >= self.chop_threshold)
        else:  # "ADX_OR_CHOP" default
            is_adx_sideways = (adx_val is not None) and (adx_val < self.adx_threshold)
            is_chop_sideways = (chop_val is not None) and (chop_val >= self.chop_threshold)
            return is_adx_sideways or is_chop_sideways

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

            # 2. Check Intrabar Stop Loss on Existing Position
            if self.position.side != PositionSide.NONE:
                if self.position.side == PositionSide.LONG and low <= self.position.stop_loss_price:
                    exit_p = min(open_p, self.position.stop_loss_price)
                    self.close_position(
                        exit_price=exit_p,
                        exit_timestamp=ts,
                        exit_reason="Stop Loss Breached",
                        apply_slippage=True
                    )
                elif self.position.side == PositionSide.SHORT and high >= self.position.stop_loss_price:
                    exit_p = max(open_p, self.position.stop_loss_price)
                    self.close_position(
                        exit_price=exit_p,
                        exit_timestamp=ts,
                        exit_reason="Stop Loss Breached",
                        apply_slippage=True
                    )

            # 3. Check Intrabar Take-Profit (Mean Reversion Target to Middle Band)
            if self.position.side != PositionSide.NONE:
                if self.position.side == PositionSide.LONG and high >= self.position.take_profit_price:
                    exit_p = max(open_p, self.position.take_profit_price)
                    self.close_position(
                        exit_price=exit_p,
                        exit_timestamp=ts,
                        exit_reason="Target Reached: Reversion to Middle Band",
                        apply_slippage=True
                    )
                elif self.position.side == PositionSide.SHORT and low <= self.position.take_profit_price:
                    exit_p = min(open_p, self.position.take_profit_price)
                    self.close_position(
                        exit_price=exit_p,
                        exit_timestamp=ts,
                        exit_reason="Target Reached: Reversion to Middle Band",
                        apply_slippage=True
                    )

            # 4. Update Indicators on Completed Candle (Zero Lookahead)
            bb_res = self.bb.update(close)
            rsi_res = self.rsi.update(close)
            adx_res = self.adx.update(high, low, close)
            chop_res = self.chop.update(high, low, close)
            atr_res = self.atr.update(high, low, close)

            # 5. Check Circuit Breakers & Floating Loss
            breaker_tripped = self.update_equity_and_breakers(ts, close, high, low)
            if breaker_tripped and self.position.side != PositionSide.NONE:
                self.close_position(
                    exit_price=close,
                    exit_timestamp=ts,
                    exit_reason=f"Emergency Close: {self.circuit_breaker_reason}",
                    apply_slippage=True
                )

            # 6. Evaluate New Entries (Only when Flat)
            if self.position.side == PositionSide.NONE and bb_res is not None and rsi_res is not None and atr_res is not None:
                if not self.circuit_breaker_active:
                    adx_val = adx_res.adx if adx_res else None
                    chop_val = chop_res.chop if chop_res else None
                    sideways = self.is_sideways_regime(adx_val, chop_val)

                    if sideways:
                        atr_val = atr_res.atr
                        sl_dist = self.atr_mult * atr_val

                        # Long Reversion: Close touches/pierces Lower Band AND RSI confirms oversold
                        if close <= bb_res.lower and rsi_res.rsi <= self.rsi_oversold:
                            if self.direction_mode in ("COMBINED", "LONG_ONLY"):
                                sl_price = close - sl_dist
                                tp_price = bb_res.middle  # Target reversion to 20 SMA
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
                                        risk_dollars=risk_dollars,
                                        take_profit_price=tp_price
                                    )

                        # Short Reversion: Close touches/pierces Upper Band AND RSI confirms overbought
                        elif close >= bb_res.upper and rsi_res.rsi >= self.rsi_overbought:
                            if self.direction_mode in ("COMBINED", "SHORT_ONLY"):
                                sl_price = close + sl_dist
                                tp_price = bb_res.middle  # Target reversion to 20 SMA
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
                                        risk_dollars=risk_dollars,
                                        take_profit_price=tp_price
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
                "bb_upper": bb_res.upper if bb_res else None,
                "bb_lower": bb_res.lower if bb_res else None,
                "bb_middle": bb_res.middle if bb_res else None,
                "rsi": rsi_res.rsi if rsi_res else None,
                "adx": adx_res.adx if adx_res else None,
                "chop": chop_res.chop if chop_res else None,
                "atr": round(atr_res.atr, 2) if atr_res else None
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
