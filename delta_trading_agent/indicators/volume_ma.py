"""
Volume Moving Average and Volume Confirmation Module (Phase 5).
Computes Volume SMA and ratio against current volume to confirm breakout impulse.
"""

from dataclasses import dataclass
from typing import Optional, List
import pandas as pd
import numpy as np


@dataclass
class VolumeMAResult:
    volume: float
    volume_sma: float
    volume_ratio: float
    is_confirmed: bool


class StatefulVolumeMA:
    def __init__(self, period: int = 20, min_ratio: float = 1.0):
        self.period = period
        self.min_ratio = min_ratio
        self.volume_history: List[float] = []
        self.last_result: Optional[VolumeMAResult] = None

    def update(self, volume: float) -> Optional[VolumeMAResult]:
        self.volume_history.append(volume)
        if len(self.volume_history) < self.period:
            return None

        recent = self.volume_history[-self.period:]
        v_sma = float(np.mean(recent))
        ratio = (volume / v_sma) if v_sma > 0 else 1.0
        confirmed = ratio >= self.min_ratio

        self.last_result = VolumeMAResult(
            volume=round(volume, 4),
            volume_sma=round(v_sma, 4),
            volume_ratio=round(ratio, 4),
            is_confirmed=confirmed
        )
        return self.last_result


def calculate_volume_ma(df: pd.DataFrame, period: int = 20, min_ratio: float = 1.0) -> pd.DataFrame:
    df_out = df.copy()
    df_out["volume_sma"] = df_out["volume"].rolling(window=period).mean()
    df_out["volume_ratio"] = df_out["volume"] / df_out["volume_sma"]
    df_out["volume_confirmed"] = df_out["volume_ratio"] >= min_ratio
    return df_out
