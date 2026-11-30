"""
Relative Strength Index (RSI) Indicator Module (Phase 5).
Calculates Wilder's standard 14-period RSI.
"""

from dataclasses import dataclass
from typing import Optional, List
import pandas as pd
import numpy as np


@dataclass
class RSIResult:
    rsi: float
    is_oversold: bool    # RSI <= oversold_threshold (default 30)
    is_overbought: bool  # RSI >= overbought_threshold (default 70)


class StatefulRSI:
    def __init__(self, period: int = 14, oversold_threshold: float = 30.0, overbought_threshold: float = 70.0):
        self.period = period
        self.oversold_threshold = oversold_threshold
        self.overbought_threshold = overbought_threshold
        self.prev_close: Optional[float] = None
        self.gains: List[float] = []
        self.losses: List[float] = []
        self.avg_gain: Optional[float] = None
        self.avg_loss: Optional[float] = None
        self.last_result: Optional[RSIResult] = None

    def update(self, close: float) -> Optional[RSIResult]:
        if self.prev_close is None:
            self.prev_close = close
            return None

        diff = close - self.prev_close
        gain = max(diff, 0.0)
        loss = max(-diff, 0.0)
        self.prev_close = close

        if self.avg_gain is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.avg_gain = float(np.mean(self.gains))
            self.avg_loss = float(np.mean(self.losses))
        else:
            self.avg_gain = (self.avg_gain * (self.period - 1) + gain) / self.period
            self.avg_loss = (self.avg_loss * (self.period - 1) + loss) / self.period

        if self.avg_loss == 0.0:
            rsi = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))

        self.last_result = RSIResult(
            rsi=round(rsi, 2),
            is_oversold=(rsi <= self.oversold_threshold),
            is_overbought=(rsi >= self.overbought_threshold)
        )
        return self.last_result


def calculate_rsi(df: pd.DataFrame, period: int = 14, oversold: float = 30.0, overbought: float = 70.0) -> pd.DataFrame:
    df_out = df.copy()
    diff = df_out["close"].diff()
    gain = diff.clip(lower=0.0)
    loss = -diff.clip(upper=0.0)

    # Wilder's exponential smoothing
    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df_out["rsi"] = 100.0 - (100.0 / (1.0 + rs))
    df_out["rsi"] = df_out["rsi"].fillna(50.0)
    df_out["rsi_oversold"] = df_out["rsi"] <= oversold
    df_out["rsi_overbought"] = df_out["rsi"] >= overbought
    return df_out
