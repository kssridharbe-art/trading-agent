"""
Donchian Channel Indicator Module (Phase 5).
Calculates highest high and lowest low over the past N completed periods.

Zero Lookahead Guarantee:
Channel values for candle t are computed strictly over the window [t-N, t-1].
The current candle t's high/low is NOT included in the channel calculation.
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np


@dataclass
class DonchianResult:
    upper: float
    lower: float
    middle: float
    bandwidth: float
    period: int
    is_breakout_high: bool  # close > upper
    is_breakout_low: bool   # close < lower


class StatefulDonchian:
    """
    Streaming Donchian Channel calculator for completed candles.
    Maintains a rolling buffer of high/low values.
    """
    def __init__(self, period: int = 20):
        self.period = period
        self.high_history: List[float] = []
        self.low_history: List[float] = []
        self.last_result: Optional[DonchianResult] = None

    def update(self, high: float, low: float, close: float) -> Optional[DonchianResult]:
        """
        Updates with completed candle (high, low, close).
        Zero Lookahead: Evaluates breakout against channel formed by prior N bars,
        then appends current high/low for future candles.
        """
        if len(self.high_history) < self.period:
            self.high_history.append(high)
            self.low_history.append(low)
            return None

        # Prior N bars strictly
        recent_highs = self.high_history[-self.period:]
        recent_lows = self.low_history[-self.period:]

        upper = float(np.max(recent_highs))
        lower = float(np.min(recent_lows))
        middle = (upper + lower) / 2.0
        bw = (upper - lower) / middle if middle > 0 else 0.0

        is_break_high = close > upper
        is_break_low = close < lower

        self.last_result = DonchianResult(
            upper=round(upper, 2),
            lower=round(lower, 2),
            middle=round(middle, 2),
            bandwidth=round(bw, 4),
            period=self.period,
            is_breakout_high=is_break_high,
            is_breakout_low=is_break_low
        )

        # Append current bar to history for subsequent bars
        self.high_history.append(high)
        self.low_history.append(low)

        return self.last_result


def calculate_donchian(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Batch Donchian calculation with strict shift(1) to avoid lookahead bias.
    """
    df_out = df.copy()
    # Shift by 1 so candle t only sees candles t-period to t-1
    df_out["donchian_upper"] = df_out["high"].shift(1).rolling(window=period).max()
    df_out["donchian_lower"] = df_out["low"].shift(1).rolling(window=period).min()
    df_out["donchian_middle"] = (df_out["donchian_upper"] + df_out["donchian_lower"]) / 2.0
    df_out["donchian_break_high"] = df_out["close"] > df_out["donchian_upper"]
    df_out["donchian_break_low"] = df_out["close"] < df_out["donchian_lower"]
    return df_out
