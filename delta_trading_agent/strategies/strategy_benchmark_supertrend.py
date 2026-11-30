"""
Benchmark Strategy: 1H SuperTrend (10, 3) + EMA 9 Method C (Phase 5).
Evaluates the baseline Phase 4 strategy under the identical Phase 5 execution and risk framework:
- Margin allocation: 10%
- Leverage: 5x
- Daily loss limit: 2%
- Portfolio max drawdown: 15%
- Max risk per trade: 0.5%
- Taker fee: 0.05%
- Slippage: 0.02%
- Funding: 0.01% per 8h
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from ..config.settings import PositionSide
from ..indicators.supertrend import StatefulSuperTrend
from ..indicators.ema import StatefulEMA
from ..indicators.atr import StatefulATR
from .base_strategy import BaseStrategyEngine, StrategyTrade


class StrategyBenchmarkSuperTrend(BaseStrategyEngine):
    def __init__(
        self,
        strategy_id: str = "BENCHMARK_SUPERTREND_EMA9",
        supertrend_length: int = 10,
        supertrend_factor: float = 3.0,
        ema_period: int = 9,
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
        self.supertrend = StatefulSuperTrend(length=supertrend_length, factor=supertrend_factor)
        self.ema = StatefulEMA(period=ema_period)
        self.atr = StatefulATR(period=14)

    def run(self, df_1h: pd.DataFrame) -> Dict[str, Any]:
        for i, row in df_1h.iterrows():
            ts = int(row["timestamp"])
            open_p = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            # 1. Intrabar Liquidation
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

            # 2. Update Indicators
            st_res = self.supertrend.update(high, low, close)
            ema_res = self.ema.update(close)
            atr_res = self.atr.update(high, low, close)

            # 3. Check Circuit Breakers & Floating Loss
            breaker_tripped = self.update_equity_and_breakers(ts, close, high, low)
            if breaker_tripped and self.position.side != PositionSide.NONE:
                self.close_position(
                    exit_price=close,
                    exit_timestamp=ts,
                    exit_reason=f"Emergency Close: {self.circuit_breaker_reason}",
                    apply_slippage=True
                )

            # 4. Evaluate SuperTrend Flip Exits
            if self.position.side != PositionSide.NONE and st_res is not None:
                if self.position.side == PositionSide.LONG and st_res.trend == -1:
                    self.close_position(
                        exit_price=close,
                        exit_timestamp=ts,
                        exit_reason="SuperTrend flipped to Bearish",
                        apply_slippage=True
                    )
                elif self.position.side == PositionSide.SHORT and st_res.trend == 1:
                    self.close_position(
                        exit_price=close,
                        exit_timestamp=ts,
                        exit_reason="SuperTrend flipped to Bullish",
                        apply_slippage=True
                    )

            # 5. Evaluate Entries (Method C: Position + Slope)
            if self.position.side == PositionSide.NONE and st_res is not None and ema_res is not None and atr_res is not None:
                if not self.circuit_breaker_active:
                    atr_val = atr_res.atr
                    sl_dist = 2.0 * atr_val  # 2.0 ATR stop distance for risk sizing

                    is_long_signal = (
                        st_res.trend == 1 and
                        close > ema_res.ema and
                        ema_res.is_slope_up
                    )
                    is_short_signal = (
                        st_res.trend == -1 and
                        close < ema_res.ema and
                        ema_res.is_slope_down
                    )

                    if is_long_signal and self.direction_mode in ("COMBINED", "LONG_ONLY"):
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

                    elif is_short_signal and self.direction_mode in ("COMBINED", "SHORT_ONLY"):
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

            # 6. Record Equity Curve Snapshot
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
                "supertrend": st_res.supertrend if st_res else None,
                "trend": st_res.trend if st_res else None,
                "ema": round(ema_res.ema, 2) if ema_res else None,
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
