"""
Harden Risk Management Module (Phase 2).
Implements:
- 70% margin allocation limit per trade (leaving 30% unallocated capital)
- Configurable leverage sizing
- Position quantity calculation for Delta Exchange (0.001 BTC per contract)
- Maximum daily loss circuit breaker (including both realized and unrealized floating P&L)
- Maximum consecutive losing trades circuit breaker
- Maximum portfolio equity drawdown circuit breaker (max_total_drawdown_pct)
- SQLite persistent risk state (restored on application restart)
- Liquidation price estimation
- Exchange minimum order validation
"""

from dataclasses import dataclass
from datetime import datetime, date, timezone
from typing import Optional, Tuple, Any
from ..config.settings import PositionSide, TradingConfig


@dataclass
class SizingResult:
    allowed: bool
    contracts: int               # Number of Delta contracts (1 contract = 0.001 BTC)
    btc_size: float              # btc quantity = contracts * contract_value
    margin_required: float       # Margin in USDT
    notional_value: float        # Total notional in USDT
    effective_leverage: float
    liquidation_price: float
    reason: str
    risk_dollars: float = 0.0    # Actual dollar risk (contracts * contract_value * sl_distance)
    risk_pct: float = 0.0        # Actual risk as % of equity
    margin_pct: float = 0.0      # Margin required as % of equity
    notional_pct: float = 0.0    # Notional exposure as % of equity


class RiskManager:
    def __init__(self, config: TradingConfig, db: Optional[Any] = None):
        self.config = config
        self.db = db
        self.contract_value = 0.001  # 1 contract = 0.001 BTC
        self.maintenance_margin_rate = 0.005  # 0.5%
        
        # Risk tracking state
        self.current_day: Optional[date] = None
        self.daily_start_capital: float = config.initial_capital
        self.daily_realized_pnl: float = 0.0
        self.consecutive_losses: int = 0
        self.circuit_breaker_active: bool = False
        self.circuit_breaker_reason: str = ""
        self.peak_equity: float = config.initial_capital

        # Restore persistent state from database if available
        if self.db is not None:
            self._restore_state_from_db()

    def _persist_state(self):
        """Saves current risk state to SQLite database."""
        if self.db is not None and hasattr(self.db, "save_risk_state"):
            d_str = self.current_day.isoformat() if self.current_day else datetime.now(timezone.utc).date().isoformat()
            self.db.save_risk_state(
                trading_date=d_str,
                daily_start_capital=self.daily_start_capital,
                daily_realized_pnl=self.daily_realized_pnl,
                consecutive_losses=self.consecutive_losses,
                circuit_breaker_active=self.circuit_breaker_active,
                circuit_breaker_reason=self.circuit_breaker_reason,
                peak_equity=self.peak_equity
            )

    def _restore_state_from_db(self):
        """Restores risk state from SQLite to prevent bypassing circuit breakers on restart."""
        try:
            state = self.db.load_risk_state()
            if state:
                self.peak_equity = float(state.get("peak_equity", self.config.initial_capital))
                if state.get("trading_date"):
                    try:
                        self.current_day = date.fromisoformat(state["trading_date"])
                    except Exception:
                        self.current_day = datetime.now(timezone.utc).date()
                self.daily_start_capital = float(state.get("daily_start_capital", self.config.initial_capital))
                self.daily_realized_pnl = float(state.get("daily_realized_pnl", 0.0))
                self.consecutive_losses = int(state.get("consecutive_losses", 0))
                self.circuit_breaker_active = bool(state.get("circuit_breaker_active", False))
                self.circuit_breaker_reason = str(state.get("circuit_breaker_reason", ""))
        except Exception:
            pass

    def reset_day_if_needed(self, current_capital: float, timestamp: Optional[int] = None):
        """Resets daily PnL counter when UTC day flips (using candle timestamp or system clock)."""
        if timestamp is not None:
            now_date = datetime.fromtimestamp(timestamp, tz=timezone.utc).date()
        else:
            now_date = datetime.now(timezone.utc).date()

        if self.current_day is None or now_date > self.current_day:
            self.current_day = now_date
            self.daily_start_capital = current_capital
            self.daily_realized_pnl = 0.0
            self.consecutive_losses = 0
            # Reset daily circuit breakers at UTC midnight (unless portfolio drawdown protection was tripped)
            if "portfolio drawdown" not in self.circuit_breaker_reason.lower():
                self.circuit_breaker_active = False
                self.circuit_breaker_reason = ""
            self._persist_state()

    def update_equity_and_check_drawdown(
        self,
        current_capital: float,
        unrealized_pnl: float,
        timestamp: Optional[int] = None
    ) -> bool:
        """
        Monitors floating intraday loss and overall portfolio equity drawdown.
        Returns True if a circuit breaker was triggered.
        """
        self.reset_day_if_needed(current_capital, timestamp)
        total_equity = current_capital + unrealized_pnl

        # 1. Update peak equity
        if total_equity > self.peak_equity:
            self.peak_equity = total_equity

        # 2. Maximum Total Equity Drawdown Protection
        if self.peak_equity > 0:
            total_drawdown_pct = (self.peak_equity - total_equity) / self.peak_equity
            if total_drawdown_pct >= self.config.max_total_drawdown_pct:
                self.circuit_breaker_active = True
                self.circuit_breaker_reason = (
                    f"Hit maximum portfolio drawdown protection ({total_drawdown_pct*100:.2f}% >= {self.config.max_total_drawdown_pct*100:.2f}%)"
                )
                self._persist_state()
                return True

        # 3. Floating Intraday Daily Loss Check (Including Unrealized PnL)
        if self.config.include_unrealized_in_daily_loss:
            effective_daily_pnl = self.daily_realized_pnl + min(0.0, unrealized_pnl)
            max_daily_loss = self.daily_start_capital * self.config.max_daily_loss_pct
            if effective_daily_pnl <= -max_daily_loss:
                self.circuit_breaker_active = True
                self.circuit_breaker_reason = (
                    f"Hit daily loss limit including floating loss ({effective_daily_pnl:.2f} USDT <= -{max_daily_loss:.2f} USDT)"
                )
                self._persist_state()
                return True

        return self.circuit_breaker_active

    def calculate_position_size(
        self,
        current_capital: float,
        price: float,
        side: PositionSide,
        timestamp: Optional[int] = None,
        stop_loss_price: Optional[float] = None,
        stop_loss_distance: Optional[float] = None
    ) -> SizingResult:
        """
        Calculates allowed contract quantity based on:
        1. Margin allocation cap (margin_allocation_pct, e.g. 10% or 70%).
        2. Leverage cap (e.g. 5x or 10x).
        3. Actual risk per trade cap (max_risk_per_trade_pct, e.g. 0.5% of equity) if stop loss provided.
        Distinguishes:
        - Margin Allocation (USDT and % of Equity)
        - Leverage
        - Notional Exposure (USDT and % of Equity)
        - Actual Risk Per Trade (USDT and % of Equity)
        """
        self.reset_day_if_needed(current_capital, timestamp)

        # Check circuit breakers
        if self.circuit_breaker_active:
            return SizingResult(
                allowed=False,
                contracts=0,
                btc_size=0.0,
                margin_required=0.0,
                notional_value=0.0,
                effective_leverage=0.0,
                liquidation_price=0.0,
                reason=f"Circuit breaker active: {self.circuit_breaker_reason}"
            )

        if current_capital <= 0 or price <= 0:
            return SizingResult(
                allowed=False,
                contracts=0,
                btc_size=0.0,
                margin_required=0.0,
                notional_value=0.0,
                effective_leverage=0.0,
                liquidation_price=0.0,
                reason="Invalid capital or price"
            )

        # 1. Margin allocation & Leverage cap
        allocated_margin = current_capital * self.config.margin_allocation_pct
        max_notional_margin = allocated_margin * self.config.leverage

        # Contract value in USDT at current price
        cost_per_contract_notional = price * self.contract_value
        if cost_per_contract_notional <= 0:
            return SizingResult(
                allowed=False,
                contracts=0,
                btc_size=0.0,
                margin_required=0.0,
                notional_value=0.0,
                effective_leverage=0.0,
                liquidation_price=0.0,
                reason="Invalid contract cost"
            )

        contracts_margin = int(max_notional_margin // cost_per_contract_notional)

        # 2. Risk per trade cap (if stop loss is specified)
        sl_dist = 0.0
        if stop_loss_distance is not None and stop_loss_distance > 0:
            sl_dist = float(stop_loss_distance)
        elif stop_loss_price is not None and stop_loss_price > 0:
            sl_dist = abs(price - float(stop_loss_price))

        max_risk_pct = getattr(self.config, "max_risk_per_trade_pct", None)
        if sl_dist > 0 and max_risk_pct is not None and max_risk_pct > 0:
            max_dollar_risk = current_capital * max_risk_pct
            dollar_risk_per_contract = sl_dist * self.contract_value
            if dollar_risk_per_contract > 0:
                contracts_risk = int(max_dollar_risk // dollar_risk_per_contract)
                contracts = min(contracts_margin, contracts_risk)
            else:
                contracts = contracts_margin
        else:
            contracts = contracts_margin

        if contracts < 1:
            limiter = "risk per trade (0.5% cap)" if (sl_dist > 0 and contracts_margin >= 1) else "margin allocation"
            return SizingResult(
                allowed=False,
                contracts=0,
                btc_size=0.0,
                margin_required=0.0,
                notional_value=0.0,
                effective_leverage=0.0,
                liquidation_price=0.0,
                reason=f"Insufficient capital ({current_capital:.2f} USDT) for minimum 1 contract under {limiter} limit at price {price:.2f}"
            )

        notional_value = contracts * cost_per_contract_notional
        margin_required = notional_value / self.config.leverage
        btc_size = round(contracts * self.contract_value, 6)
        effective_leverage = notional_value / current_capital

        risk_dollars = round(contracts * self.contract_value * sl_dist, 4) if sl_dist > 0 else 0.0
        risk_pct = round(risk_dollars / current_capital * 100.0, 4) if current_capital > 0 else 0.0
        margin_pct = round(margin_required / current_capital * 100.0, 4) if current_capital > 0 else 0.0
        notional_pct = round(notional_value / current_capital * 100.0, 4) if current_capital > 0 else 0.0

        # Liquidation price estimation
        liq_price = self.calculate_liquidation_price(
            entry_price=price,
            side=side,
            leverage=self.config.leverage,
            notional=notional_value,
            include_liquidation_fee=True
        )

        return SizingResult(
            allowed=True,
            contracts=contracts,
            btc_size=btc_size,
            margin_required=round(margin_required, 4),
            notional_value=round(notional_value, 4),
            effective_leverage=round(effective_leverage, 2),
            liquidation_price=round(liq_price, 2),
            reason="Size validated against margin allocation, leverage, and risk limits",
            risk_dollars=risk_dollars,
            risk_pct=risk_pct,
            margin_pct=margin_pct,
            notional_pct=notional_pct
        )

    def get_maintenance_margin_rate(self, notional: float = 0.0) -> float:
        """Delta Exchange BTCUSDT tiered maintenance margin schedule."""
        if notional <= 100000.0:
            return 0.005  # Tier 1: 0.5%
        elif notional <= 500000.0:
            return 0.010  # Tier 2: 1.0%
        elif notional <= 1000000.0:
            return 0.015  # Tier 3: 1.5%
        else:
            return 0.020  # Tier 4: 2.0%

    def calculate_liquidation_price(
        self,
        entry_price: float,
        side: PositionSide,
        leverage: float,
        notional: float = 0.0,
        include_liquidation_fee: bool = False
    ) -> float:
        """
        Exact Delta Exchange isolated liquidation price:
        Includes tiered maintenance margin requirement and 0.50% liquidation fee penalty.
        For LONG:  Entry * (1.0 - 1/leverage + MMR + LiquidationFee)
        For SHORT: Entry * (1.0 + 1/leverage - MMR - LiquidationFee)
        """
        if leverage <= 0:
            return 0.0

        mmr = self.get_maintenance_margin_rate(notional)
        liq_fee = getattr(self.config, "liquidation_fee_rate", 0.005) if include_liquidation_fee else 0.0

        if side == PositionSide.LONG:
            liq = entry_price * (1.0 - (1.0 / leverage) + mmr + liq_fee)
            return max(liq, 0.0)
        elif side == PositionSide.SHORT:
            liq = entry_price * (1.0 + (1.0 / leverage) - mmr - liq_fee)
            return liq
        return 0.0

    def check_intrabar_liquidation(
        self,
        pos: Any,
        bar_high: float,
        bar_low: float
    ) -> Tuple[bool, bool, float]:
        """
        Audits intrabar high/low movements against liquidation price:
        Returns: (is_liquidated, is_near_liquidation, margin_ratio)
        - is_liquidated: True if adverse price breaches liquidation price.
        - is_near_liquidation: True if price came within 2% of liquidation price.
        - margin_ratio: ratio of adverse excursion to liquidation distance (>= 1.0 = liquidated).
        """
        if pos.side == PositionSide.NONE or pos.contracts == 0 or pos.liquidation_price <= 0:
            return False, False, 0.0

        if pos.side == PositionSide.LONG:
            liq_dist = pos.entry_price - pos.liquidation_price
            adverse_move = pos.entry_price - bar_low
            margin_ratio = (adverse_move / liq_dist) if liq_dist > 0 else 0.0
            is_liquidated = bar_low <= pos.liquidation_price
            is_near = (bar_low - pos.liquidation_price) / pos.entry_price <= 0.02
            return is_liquidated, is_near, round(margin_ratio, 4)

        elif pos.side == PositionSide.SHORT:
            liq_dist = pos.liquidation_price - pos.entry_price
            adverse_move = bar_high - pos.entry_price
            margin_ratio = (adverse_move / liq_dist) if liq_dist > 0 else 0.0
            is_liquidated = bar_high >= pos.liquidation_price
            is_near = (pos.liquidation_price - bar_high) / pos.entry_price <= 0.02
            return is_liquidated, is_near, round(margin_ratio, 4)

        return False, False, 0.0

    def record_trade_result(self, net_pnl: float, current_capital: float, timestamp: Optional[int] = None):
        """
        Updates consecutive loss count and daily PnL limit checks.
        """
        self.reset_day_if_needed(current_capital, timestamp)
        self.daily_realized_pnl += net_pnl

        # Track consecutive losses
        if net_pnl < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= self.config.max_consecutive_losses:
                self.circuit_breaker_active = True
                self.circuit_breaker_reason = (
                    f"Hit maximum consecutive losing trades ({self.consecutive_losses} >= {self.config.max_consecutive_losses})"
                )
        else:
            self.consecutive_losses = 0

        # Track daily loss limit
        max_daily_loss = self.daily_start_capital * self.config.max_daily_loss_pct
        if self.daily_realized_pnl <= -max_daily_loss:
            self.circuit_breaker_active = True
            self.circuit_breaker_reason = (
                f"Hit daily loss limit ({self.daily_realized_pnl:.2f} USDT <= -{max_daily_loss:.2f} USDT)"
            )

        # Update peak equity
        if current_capital > self.peak_equity:
            self.peak_equity = current_capital

        self._persist_state()
