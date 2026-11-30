"""
Bollinger Bands Indicator Module (Phase 5).
Calculates 20-period SMA and standard deviation bands.
Used for Mean Reversion identification.
"""

from dataclasses import dataclass
from typing import Optional, List
import pandas as pd
import numpy as np


@dataclass
class BollingerBandsResult:
    upper: float
    lower: float
    middle: float
    bandwidth: float
    percent_b: float
    std_dev: float
    is_touching_upper: bool  # close >= upper
    is_touching_lower: bool  # close <= lower


class StatefulBollingerBands:
    def __init__(self, period: int = 20, num_std: float = 2.0):
        self.period = period
        self.num_std = num_std
        self.close_history: List[float] = []
        self.last_result: Optional[BollingerBandsResult] = None

    def update(self, close: float) -> Optional[BollingerBandsResult]:
        self.close_history.append(close)
        if len(self.close_history) < self.period:
            return None

        recent = self.close_history[-self.period:]
        middle = float(np.mean(recent))
        std = float(np.std(recent, ddof=0))
        upper = middle + self.num_std * std
        lower = middle - self.num_std * std

        bw = ((upper - lower) / middle) if middle > 0 else 0.0
        pct_b = ((close - lower) / (upper - lower)) if (upper - lower) > 0 else 0.5

        self.last_result = BollingerBandsResult(
            upper=round(upper, 2),
            lower=round(lower, 2),
            middle=round(middle, 2),
            bandwidth=round(bw, 4),
            percent_b=round(pct_b, 4),
            std_dev=round(std, 2),
            is_touching_upper=(close >= upper),
            is_touching_lower=(close <= lower)
        )
        return self.last_result


def calculate_bollinger_bands(df: pd.DataFrame, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    df_out = df.copy()
    df_out["bb_middle"] = df_out["close"].rolling(window=period).mean()
    df_out["bb_std"] = df_out["close"].rolling(window=period).std(ddof=0)
    df_out["bb_upper"] = df_out["bb_middle"] + num_std * df_out["bb_std"]
    df_out["bb_lower"] = df_out["bb_middle"] - num_std * df_out["bb_std"]
    df_out["bb_bandwidth"] = (df_out["bb_upper"] - df_out["bb_lower"]) / df_out["bb_middle"]
    df_out["bb_pct_b"] = (df_out["close"] - df_out["bb_lower"]) / (df_out["bb_upper"] - df_out["bb_lower"])
    return df_out
