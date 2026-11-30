"""
Base Strategy and Execution Engine for Phase 5 Research.
Implements:
1. Strict financial reconciliation: Gross P&L - Fees - Funding = Net P&L.
2. Distinct accounting: Margin Allocation (<=10%), Leverage (<=5x), Notional Exposure, Dollar Risk Per Trade (<=0.5%).
3. Circuit breaker emergency closure: 2% daily loss limit, 15% portfolio max drawdown.
4. Intrabar liquidation checks using Delta Exchange tiered MMR schedule + 0.5% liquidation buffer.
5. Chronological partition attribution by exit timestamp (60% IS, 20% Val, 20% OOS).
6. Zero lookahead bias and completed candles only.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone, date
from typing import Optional, List, Dict, Any, Tuple
import pandas as pd
import numpy as np

from ..config.settings import PositionSide, TradingConfig


@dataclass
class StrategyPosition:
    side: PositionSide = PositionSide.NONE
    entry_price: float = 0.0
    contracts: int = 0
    btc_size: float = 0.0
    margin_used: float = 0.0
    entry_timestamp: int = 0
    leverage: float = 5.0
    liquidation_price: float = 0.0
    stop_loss_price: float = 0.0
    trailing_stop_price: float = 0.0
    take_profit_price: float = 0.0
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    max_adverse_excursion: float = 0.0
    highest_close: float = 0.0
    lowest_close: float = 0.0
    notional_exposure: float = 0.0
    risk_dollars: float = 0.0
    risk_pct: float = 0.0


@dataclass
class StrategyTrade:
    trade_id: str
    strategy_id: str
    symbol: str
    side: str
    entry_timestamp: int
    exit_timestamp: int
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    contracts: int
    btc_size: float
    margin_used: float
    notional_exposure: float
    leverage: float
    gross_pnl: float
    entry_fee: float
    exit_fee: float
    funding_fee: float
    total_fees_funding: float
    net_pnl: float
    return_pct: float
    exit_reason: str
    risk_dollars: float
    risk_pct: float
    max_adverse_excursion_usdt: float
    max_adverse_excursion_pct: float
    liquidation_price: float
    partition: str = "IN_SAMPLE"


class BaseStrategyEngine:
    def __init__(
        self,
        strategy_id: str,
        initial_capital: float = 10000.0,
        margin_allocation_pct: float = 0.10,  # Max 10% margin allocation
        leverage: float = 5.0,                # Max 5x leverage
        max_daily_loss_pct: float = 0.02,     # 2% daily loss limit
        max_total_drawdown_pct: float = 0.15, # 15% portfolio max drawdown
        max_risk_per_trade_pct: float = 0.005,# 0.5% max risk per trade
        taker_fee_rate: float = 0.0005,       # 0.05% taker fee
        slippage_pct: float = 0.0002,         # 0.02% slippage
        est_funding_fee_8h: float = 0.0001,   # 0.01% per 8h funding
        tick_size: float = 0.5,
        contract_value: float = 0.001,        # 1 contract = 0.001 BTC
        direction_mode: str = "COMBINED",     # COMBINED, LONG_ONLY, SHORT_ONLY
        is_end_ts: int = 0,
        val_end_ts: int = 0
    ):
        self.strategy_id = strategy_id
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.margin_allocation_pct = margin_allocation_pct
        self.leverage = leverage
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_total_drawdown_pct = max_total_drawdown_pct
        self.max_risk_per_trade_pct = max_risk_per_trade_pct
        self.taker_fee_rate = taker_fee_rate
        self.slippage_pct = slippage_pct
        self.est_funding_fee_8h = est_funding_fee_8h
        self.tick_size = tick_size
        self.contract_value = contract_value
        self.direction_mode = direction_mode.upper()
        self.is_end_ts = is_end_ts
        self.val_end_ts = val_end_ts

        # Risk state
        self.current_day: Optional[date] = None
        self.daily_start_capital = initial_capital
        self.daily_realized_pnl = 0.0
        self.peak_equity = initial_capital
        self.consecutive_losses = 0
        self.circuit_breaker_active = False
        self.circuit_breaker_reason = ""

        # Position and trade tracking
        self.position = StrategyPosition()
        self.trades: List[StrategyTrade] = []
        self.equity_curve: List[Dict[str, Any]] = []
        self.trade_counter = 0
        self.liquidation_events = 0
        self.near_liquidation_events = 0

    def round_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 2)

    def reset_day_if_needed(self, ts: int):
        cur_date = datetime.fromtimestamp(ts, timezone.utc).date()
        if self.current_day is None or cur_date > self.current_day:
            self.current_day = cur_date
            self.daily_start_capital = self.current_capital
            self.daily_realized_pnl = 0.0
            # Reset daily circuit breaker if it was daily loss (portfolio drawdown persists)
            if "portfolio drawdown" not in self.circuit_breaker_reason.lower():
                self.circuit_breaker_active = False
                self.circuit_breaker_reason = ""

    def get_partition(self, ts: int) -> str:
        if self.is_end_ts > 0 and ts <= self.is_end_ts:
            return "IN_SAMPLE"
        elif self.val_end_ts > 0 and ts <= self.val_end_ts:
            return "VALIDATION"
        else:
            return "OUT_OF_SAMPLE"

    def get_maintenance_margin_rate(self, notional: float) -> float:
        if notional <= 100000.0:
            return 0.005  # 0.5%
        elif notional <= 500000.0:
            return 0.010  # 1.0%
        elif notional <= 1000000.0:
            return 0.015  # 1.5%
        else:
            return 0.020  # 2.0%

    def calculate_liquidation_price(self, entry_price: float, side: PositionSide, notional: float) -> float:
        mmr = self.get_maintenance_margin_rate(notional)
        liq_fee = 0.005  # 0.5% buffer
        if side == PositionSide.LONG:
            liq = entry_price * (1.0 - (1.0 / self.leverage) + mmr + liq_fee)
            return max(0.0, liq)
        elif side == PositionSide.SHORT:
            liq = entry_price * (1.0 + (1.0 / self.leverage) - mmr - liq_fee)
            return liq
        return 0.0

    def check_intrabar_liquidation(self, high: float, low: float) -> Tuple[bool, bool]:
        if self.position.side == PositionSide.NONE or self.position.contracts == 0:
            return False, False

        liq_p = self.position.liquidation_price
        if self.position.side == PositionSide.LONG:
            is_liq = (low <= liq_p)
            is_near = ((low - liq_p) / self.position.entry_price <= 0.02)
            return is_liq, is_near
        elif self.position.side == PositionSide.SHORT:
            is_liq = (high >= liq_p)
            is_near = ((liq_p - high) / self.position.entry_price <= 0.02)
            return is_liq, is_near
        return False, False

    def update_equity_and_breakers(self, ts: int, close: float, high: Optional[float] = None, low: Optional[float] = None) -> bool:
        self.reset_day_if_needed(ts)

        # Update unrealized PnL
        if self.position.side != PositionSide.NONE and self.position.contracts > 0:
            self.position.current_price = close
            btc = self.position.btc_size
            if self.position.side == PositionSide.LONG:
                self.position.unrealized_pnl = btc * (close - self.position.entry_price)
                b_low = low if low is not None else close
                adverse = max(0.0, self.position.entry_price - b_low)
                self.position.max_adverse_excursion = max(self.position.max_adverse_excursion, adverse)
                self.position.highest_close = max(self.position.highest_close, close)
            else:
                self.position.unrealized_pnl = btc * (self.position.entry_price - close)
                b_high = high if high is not None else close
                adverse = max(0.0, b_high - self.position.entry_price)
                self.position.max_adverse_excursion = max(self.position.max_adverse_excursion, adverse)
                self.position.lowest_close = min(self.position.lowest_close, close)
        else:
            self.position.unrealized_pnl = 0.0

        total_equity = self.current_capital + self.position.unrealized_pnl
        if total_equity > self.peak_equity:
            self.peak_equity = total_equity

        # Portfolio Max Drawdown Breaker (15%)
        if self.peak_equity > 0:
            dd_pct = (self.peak_equity - total_equity) / self.peak_equity
            if dd_pct >= self.max_total_drawdown_pct:
                self.circuit_breaker_active = True
                self.circuit_breaker_reason = f"Portfolio Drawdown Breaker ({dd_pct*100:.2f}% >= {self.max_total_drawdown_pct*100:.2f}%)"
                return True

        # Daily Loss Limit (2% including floating loss)
        effective_daily_pnl = self.daily_realized_pnl + min(0.0, self.position.unrealized_pnl)
        max_daily_loss = self.daily_start_capital * self.max_daily_loss_pct
        if effective_daily_pnl <= -max_daily_loss:
            self.circuit_breaker_active = True
            self.circuit_breaker_reason = f"Daily Loss Breaker ({effective_daily_pnl:.2f} <= -{max_daily_loss:.2f} USDT, {self.max_daily_loss_pct*100:.1f}%)"
            return True

        return self.circuit_breaker_active

    def calculate_position_size(self, price: float, sl_distance: float) -> Tuple[bool, int, float, float, float, str]:
        """
        Returns: (allowed, contracts, margin_required, notional, risk_dollars, reason)
        Distinguishes:
        - Margin Allocation (max 10% equity)
        - Leverage (max 5x)
        - Notional Exposure (contracts * 0.001 * price)
        - Actual Risk Per Trade (contracts * 0.001 * sl_distance <= 0.5% equity)
        """
        if self.circuit_breaker_active:
            return False, 0, 0.0, 0.0, 0.0, f"Circuit breaker active: {self.circuit_breaker_reason}"

        if self.current_capital <= 0 or price <= 0:
            return False, 0, 0.0, 0.0, 0.0, "Invalid capital or price"

        cost_per_contract = price * self.contract_value
        if cost_per_contract <= 0:
            return False, 0, 0.0, 0.0, 0.0, "Invalid contract cost"

        # Margin cap (10% equity) and Leverage (5x)
        margin_cap = self.current_capital * self.margin_allocation_pct
        max_notional = margin_cap * self.leverage
        contracts_margin = int(max_notional // cost_per_contract)

        # Risk cap (0.5% equity)
        if sl_distance > 0:
            max_risk_dollars = self.current_capital * self.max_risk_per_trade_pct
            risk_per_contract = sl_distance * self.contract_value
            contracts_risk = int(max_risk_dollars // risk_per_contract) if risk_per_contract > 0 else contracts_margin
            contracts = min(contracts_margin, contracts_risk)
        else:
            contracts = contracts_margin

        if contracts < 1:
            return False, 0, 0.0, 0.0, 0.0, f"Capital/Risk constraint below minimum 1 contract at price {price:.2f}"

        notional = contracts * cost_per_contract
        margin_req = notional / self.leverage
        risk_dollars = contracts * self.contract_value * sl_distance if sl_distance > 0 else 0.0

        return True, contracts, margin_req, notional, risk_dollars, "Approved"

    def open_position(
        self,
        side: PositionSide,
        price: float,
        timestamp: int,
        contracts: int,
        margin_req: float,
        notional: float,
        sl_price: float,
        risk_dollars: float,
        take_profit_price: float = 0.0
    ):
        # Apply market slippage: Long buys at price * (1 + slippage), Short sells at price * (1 - slippage)
        exec_price = self.round_tick(price * (1.0 + self.slippage_pct) if side == PositionSide.LONG else price * (1.0 - self.slippage_pct))
        btc_size = round(contracts * self.contract_value, 6)
        liq_p = self.calculate_liquidation_price(exec_price, side, notional)

        risk_pct = (risk_dollars / self.current_capital * 100.0) if self.current_capital > 0 else 0.0

        self.position = StrategyPosition(
            side=side,
            entry_price=exec_price,
            contracts=contracts,
            btc_size=btc_size,
            margin_used=round(margin_req, 4),
            entry_timestamp=timestamp,
            leverage=self.leverage,
            liquidation_price=round(liq_p, 2),
            stop_loss_price=round(sl_price, 2),
            trailing_stop_price=round(sl_price, 2),
            take_profit_price=round(take_profit_price, 2),
            current_price=exec_price,
            unrealized_pnl=0.0,
            max_adverse_excursion=0.0,
            highest_close=exec_price,
            lowest_close=exec_price,
            notional_exposure=round(notional, 4),
            risk_dollars=round(risk_dollars, 4),
            risk_pct=round(risk_pct, 4)
        )

    def close_position(
        self,
        exit_price: float,
        exit_timestamp: int,
        exit_reason: str,
        fee_rate: Optional[float] = None,
        apply_slippage: bool = True
    ) -> StrategyTrade:
        if self.position.side == PositionSide.NONE or self.position.contracts == 0:
            raise ValueError("No active position to close")

        pos = self.position
        # Exit execution price with slippage
        if apply_slippage:
            if pos.side == PositionSide.LONG:
                exec_exit_price = self.round_tick(exit_price * (1.0 - self.slippage_pct))
            else:
                exec_exit_price = self.round_tick(exit_price * (1.0 + self.slippage_pct))
        else:
            exec_exit_price = self.round_tick(exit_price)

        f_rate = fee_rate if fee_rate is not None else self.taker_fee_rate

        # Gross PnL
        btc = pos.btc_size
        if pos.side == PositionSide.LONG:
            gross_pnl = btc * (exec_exit_price - pos.entry_price)
        else:
            gross_pnl = btc * (pos.entry_price - exec_exit_price)

        # Fees
        entry_notional = btc * pos.entry_price
        exit_notional = btc * exec_exit_price
        entry_fee = entry_notional * self.taker_fee_rate
        exit_fee = exit_notional * f_rate

        # Funding (0.01% per 8h)
        duration_hours = max((exit_timestamp - pos.entry_timestamp) / 3600.0, 0.0)
        funding_periods = duration_hours / 8.0
        funding_fee = entry_notional * self.est_funding_fee_8h * funding_periods

        total_fees = entry_fee + exit_fee + funding_fee
        net_pnl = gross_pnl - total_fees

        self.current_capital += net_pnl
        self.daily_realized_pnl += net_pnl

        # Track consecutive losses
        if net_pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        self.trade_counter += 1
        partition = self.get_partition(exit_timestamp)

        ret_pct = (net_pnl / pos.margin_used * 100.0) if pos.margin_used > 0 else 0.0
        mae_usdt = round(pos.max_adverse_excursion * btc, 4)
        mae_pct = round((pos.max_adverse_excursion / pos.entry_price * 100.0) if pos.entry_price > 0 else 0.0, 2)

        dt_entry = datetime.fromtimestamp(pos.entry_timestamp, timezone.utc).strftime("%Y-%m-%d %H:%M")
        dt_exit = datetime.fromtimestamp(exit_timestamp, timezone.utc).strftime("%Y-%m-%d %H:%M")

        trade = StrategyTrade(
            trade_id=f"{self.strategy_id}-TRD-{self.trade_counter:04d}",
            strategy_id=self.strategy_id,
            symbol="BTCUSDT",
            side=pos.side.value,
            entry_timestamp=pos.entry_timestamp,
            exit_timestamp=exit_timestamp,
            entry_date=dt_entry,
            exit_date=dt_exit,
            entry_price=pos.entry_price,
            exit_price=exec_exit_price,
            contracts=pos.contracts,
            btc_size=btc,
            margin_used=pos.margin_used,
            notional_exposure=pos.notional_exposure,
            leverage=pos.leverage,
            gross_pnl=round(gross_pnl, 4),
            entry_fee=round(entry_fee, 4),
            exit_fee=round(exit_fee, 4),
            funding_fee=round(funding_fee, 4),
            total_fees_funding=round(total_fees, 4),
            net_pnl=round(net_pnl, 4),
            return_pct=round(ret_pct, 2),
            exit_reason=exit_reason,
            risk_dollars=pos.risk_dollars,
            risk_pct=pos.risk_pct,
            max_adverse_excursion_usdt=mae_usdt,
            max_adverse_excursion_pct=mae_pct,
            liquidation_price=pos.liquidation_price,
            partition=partition
        )
        self.trades.append(trade)
        self.position = StrategyPosition()
        return trade
