"""
Phase 5: Independent Strategy Research and Comparative Backtesting Suite.
Instrument: BTCUSDT Perpetual (Delta Exchange) | Period: 24-Month Continuous 1-Hour Data
Author: Antigravity DeepMind Agent

Evaluates Three Alternative Strategies + Phase 4 Benchmark:
1. Strategy A: 4H Trend Breakout (Donchian 20 and 55, Volume confirmation, ATR trailing exit)
2. Strategy B: 1H Mean Reversion (Bollinger Bands 20,2, RSI 14, Sideways ADX/Chop regime filter)
3. Strategy C: 1H Trend Pullback (4H EMA 50/200 HTF alignment, 1H EMA 20/50 pullback, ATR trailing exit)
4. Benchmark: 1H SuperTrend (10,3) + EMA 9 Method C (Phase 4 baseline)

Execution Standards:
- Starting capital: 10,000 USDT
- Margin allocation: 10%
- Leverage: 5x
- Daily loss limit: 2% of starting daily equity (circuit breaker with emergency close)
- Portfolio max drawdown: 15% (circuit breaker with emergency close)
- Max risk per trade: 0.5% of equity (strict ATR-based dollar risk cap)
- Taker fee: 0.05% baseline
- Slippage: 0.02% baseline
- Funding: 0.01% per 8 hours
- Partitions: 60% In-Sample, 20% Validation, 20% Out-of-Sample (chronological, no forced close at boundaries)
- Attribution: By exit timestamp

Outputs:
- phase5_comparison_report.csv
- phase5_partition_reconciliation.csv
- phase5_trade_by_trade_audit.csv
- phase5_monthly_performance.csv
- phase5_regime_robustness.csv
- phase5_sensitivity_report.csv
- equity_curves_phase5/<config_id>_equity_curve.csv
"""

import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np

from delta_trading_agent.strategies import (
    StrategyADonchian,
    StrategyBMeanReversion,
    StrategyCTrendPullback,
    StrategyBenchmarkSuperTrend,
    StrategyTrade
)
from delta_trading_agent.indicators.adx import calculate_adx
from delta_trading_agent.indicators.choppiness import calculate_choppiness
from delta_trading_agent.indicators.atr import calculate_atr

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_24M = os.path.join(DATA_DIR, "candles_BTCUSDT_1h_730d.csv")
EQUITY_DIR = os.path.join(os.path.dirname(__file__), "equity_curves_phase5")
os.makedirs(EQUITY_DIR, exist_ok=True)


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["timestamp"] = df["timestamp"].astype(int)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.sort_values(by="timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def calculate_metrics(trades: List[StrategyTrade], equity_curve: List[Dict[str, Any]], initial_capital: float = 10000.0) -> Dict[str, Any]:
    n_trades = len(trades)
    if n_trades == 0:
        return {
            "total_trades": 0,
            "win_trades": 0,
            "loss_trades": 0,
            "win_rate_pct": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "profit_factor": 0.0,
            "gross_pnl": 0.0,
            "fees_and_funding": 0.0,
            "net_pnl": 0.0,
            "net_return_pct": 0.0,
            "expectancy_per_trade": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "win_loss_payoff": 0.0,
            "max_consecutive_losses": 0,
            "max_drawdown_amount": 0.0,
            "max_drawdown_pct": 0.0,
            "max_daily_loss": 0.0,
            "turnover": 0.0,
            "exposure_pct": 0.0
        }

    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    n_wins = len(wins)
    n_losses = len(losses)
    win_rate = (n_wins / n_trades) * 100.0

    gross_profit = sum(t.gross_pnl for t in trades if t.gross_pnl > 0)
    gross_loss = abs(sum(t.gross_pnl for t in trades if t.gross_pnl < 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    gross_pnl = sum(t.gross_pnl for t in trades)
    fees_and_funding = sum(t.total_fees_funding for t in trades)
    net_pnl = sum(t.net_pnl for t in trades)
    net_ret = (net_pnl / initial_capital) * 100.0
    expectancy = net_pnl / n_trades

    avg_win = (sum(t.net_pnl for t in wins) / n_wins) if n_wins > 0 else 0.0
    avg_loss = (sum(t.net_pnl for t in losses) / n_losses) if n_losses > 0 else 0.0
    payoff = (abs(avg_win / avg_loss)) if abs(avg_loss) > 0 else 0.0

    # Consecutive losses
    max_consec = 0
    cur_consec = 0
    for t in trades:
        if t.net_pnl < 0:
            cur_consec += 1
            max_consec = max(max_consec, cur_consec)
        else:
            cur_consec = 0

    # Max Drawdown from equity curve
    max_dd_amt = 0.0
    max_dd_pct = 0.0
    peak = initial_capital
    if equity_curve:
        for pt in equity_curve:
            eq = pt["total_equity"]
            if eq > peak:
                peak = eq
            dd_amt = peak - eq
            dd_pct = (dd_amt / peak) * 100.0 if peak > 0 else 0.0
            if dd_amt > max_dd_amt:
                max_dd_amt = dd_amt
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

    # Max Daily Loss
    daily_pnls: Dict[str, float] = {}
    for t in trades:
        d = t.exit_date.split(" ")[0]
        daily_pnls[d] = daily_pnls.get(d, 0.0) + t.net_pnl
    worst_daily = min(daily_pnls.values()) if daily_pnls else 0.0
    max_daily_loss = abs(worst_daily) if worst_daily < 0 else 0.0

    # Turnover & Exposure
    turnover = sum(t.notional_exposure * 2.0 for t in trades)  # Entry + Exit
    total_bars = len(equity_curve) if equity_curve else 1
    in_pos_bars = sum(1 for pt in equity_curve if pt.get("position", "NONE") != "NONE")
    exposure_pct = (in_pos_bars / total_bars) * 100.0 if total_bars > 0 else 0.0

    return {
        "total_trades": n_trades,
        "win_trades": n_wins,
        "loss_trades": n_losses,
        "win_rate_pct": round(win_rate, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "profit_factor": round(profit_factor, 2),
        "gross_pnl": round(gross_pnl, 2),
        "fees_and_funding": round(fees_and_funding, 2),
        "net_pnl": round(net_pnl, 2),
        "net_return_pct": round(net_ret, 2),
        "expectancy_per_trade": round(expectancy, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "win_loss_payoff": round(payoff, 2),
        "max_consecutive_losses": max_consec,
        "max_drawdown_amount": round(max_dd_amt, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_daily_loss": round(max_daily_loss, 2),
        "turnover": round(turnover, 2),
        "exposure_pct": round(exposure_pct, 2)
    }


def classify_market_regimes(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Pre-calculates ADX, Choppiness, and ATR% to label market regimes for each 1H bar."""
    df = df_1h.copy()
    df_adx = calculate_adx(df, period=14)
    df_chop = calculate_choppiness(df, period=14)
    df_atr = calculate_atr(df, period=14)

    df["adx"] = df_adx["adx"]
    df["chop"] = df_chop["chop"]
    df["atr_pct"] = df_atr["atr_pct"]

    # Regime labels:
    # TRENDING: ADX >= 25 and Chop < 38.2
    # SIDEWAYS: ADX < 20 or Chop >= 61.8
    # HIGH_VOLATILITY: ATR% > 0.30%
    def get_regime(row):
        is_high_vol = row["atr_pct"] > 0.30
        is_trending = row["adx"] >= 25.0 and row["chop"] < 38.2
        is_sideways = row["adx"] < 20.0 or row["chop"] >= 61.8
        
        if is_high_vol:
            return "HIGH_VOLATILITY"
        elif is_trending:
            return "TRENDING"
        elif is_sideways:
            return "SIDEWAYS"
        else:
            return "NORMAL"

    df["regime"] = df.apply(get_regime, axis=1)
    return df


def run_all_phase5_research():
    print("=" * 80)
    print("STARTING PHASE 5: INDEPENDENT STRATEGY RESEARCH & COMPARATIVE BACKTESTING")
    print("=" * 80)

    # 1. Load Data & Audit Boundaries
    print(f"Loading historical continuous 24-Month 1H dataset: {DATA_24M}...")
    df_1h = load_data(DATA_24M)
    n_candles = len(df_1h)
    print(f"Loaded {n_candles} completed 1-hour candles.")
    
    idx_is_end = int(n_candles * 0.60)
    idx_val_end = int(n_candles * 0.80)
    
    is_end_ts = int(df_1h["timestamp"].iloc[idx_is_end])
    val_end_ts = int(df_1h["timestamp"].iloc[idx_val_end])

    dt_start = datetime.fromtimestamp(df_1h["timestamp"].iloc[0], timezone.utc).strftime("%Y-%m-%d %H:%M")
    dt_is_end = datetime.fromtimestamp(is_end_ts, timezone.utc).strftime("%Y-%m-%d %H:%M")
    dt_val_end = datetime.fromtimestamp(val_end_ts, timezone.utc).strftime("%Y-%m-%d %H:%M")
    dt_end = datetime.fromtimestamp(df_1h["timestamp"].iloc[-1], timezone.utc).strftime("%Y-%m-%d %H:%M")

    print(f"Chronological Partitions:")
    print(f"  In-Sample (60%):   {dt_start} -> {dt_is_end} ({idx_is_end} bars)")
    print(f"  Validation (20%):  {dt_is_end} -> {dt_val_end} ({idx_val_end - idx_is_end} bars)")
    print(f"  Out-of-Sample (20%): {dt_val_end} -> {dt_end} ({n_candles - idx_val_end} bars)")

    # 2. Pre-classify market regimes for regime robustness analysis
    print("Classifying hourly market regimes (Trending, Sideways, High Volatility)...")
    df_regimes = classify_market_regimes(df_1h)
    regime_map = dict(zip(df_regimes["timestamp"], df_regimes["regime"]))

    # 3. Define Strategy Suites for Primary Comparative Matrix
    configs = [
        # Strategy A: 4H Trend Breakout (Donchian 20)
        {"id": "Strategy_A_Donchian20_Combined", "cls": StrategyADonchian, "kwargs": {"strategy_id": "StratA_Donchian20_Comb", "donchian_period": 20, "direction_mode": "COMBINED"}},
        {"id": "Strategy_A_Donchian20_LongOnly", "cls": StrategyADonchian, "kwargs": {"strategy_id": "StratA_Donchian20_Long", "donchian_period": 20, "direction_mode": "LONG_ONLY"}},
        {"id": "Strategy_A_Donchian20_ShortOnly", "cls": StrategyADonchian, "kwargs": {"strategy_id": "StratA_Donchian20_Short", "donchian_period": 20, "direction_mode": "SHORT_ONLY"}},

        # Strategy A: 4H Trend Breakout (Donchian 55)
        {"id": "Strategy_A_Donchian55_Combined", "cls": StrategyADonchian, "kwargs": {"strategy_id": "StratA_Donchian55_Comb", "donchian_period": 55, "direction_mode": "COMBINED"}},
        {"id": "Strategy_A_Donchian55_LongOnly", "cls": StrategyADonchian, "kwargs": {"strategy_id": "StratA_Donchian55_Long", "donchian_period": 55, "direction_mode": "LONG_ONLY"}},
        {"id": "Strategy_A_Donchian55_ShortOnly", "cls": StrategyADonchian, "kwargs": {"strategy_id": "StratA_Donchian55_Short", "donchian_period": 55, "direction_mode": "SHORT_ONLY"}},

        # Strategy B: 1H Mean Reversion
        {"id": "Strategy_B_MeanReversion_Combined", "cls": StrategyBMeanReversion, "kwargs": {"strategy_id": "StratB_MeanRev_Comb", "direction_mode": "COMBINED", "regime_filter_mode": "ADX_OR_CHOP"}},
        {"id": "Strategy_B_MeanReversion_LongOnly", "cls": StrategyBMeanReversion, "kwargs": {"strategy_id": "StratB_MeanRev_Long", "direction_mode": "LONG_ONLY", "regime_filter_mode": "ADX_OR_CHOP"}},
        {"id": "Strategy_B_MeanReversion_ShortOnly", "cls": StrategyBMeanReversion, "kwargs": {"strategy_id": "StratB_MeanRev_Short", "direction_mode": "SHORT_ONLY", "regime_filter_mode": "ADX_OR_CHOP"}},

        # Strategy C: 1H Trend Pullback
        {"id": "Strategy_C_TrendPullback_Combined", "cls": StrategyCTrendPullback, "kwargs": {"strategy_id": "StratC_TrendPullback_Comb", "direction_mode": "COMBINED"}},
        {"id": "Strategy_C_TrendPullback_LongOnly", "cls": StrategyCTrendPullback, "kwargs": {"strategy_id": "StratC_TrendPullback_Long", "direction_mode": "LONG_ONLY"}},
        {"id": "Strategy_C_TrendPullback_ShortOnly", "cls": StrategyCTrendPullback, "kwargs": {"strategy_id": "StratC_TrendPullback_Short", "direction_mode": "SHORT_ONLY"}},

        # Benchmark: Phase 4 Baseline SuperTrend (10,3) + EMA 9 Method C
        {"id": "Benchmark_SuperTrend_EMA9_Combined", "cls": StrategyBenchmarkSuperTrend, "kwargs": {"strategy_id": "Bench_SuperTrend_Comb", "direction_mode": "COMBINED"}},
        {"id": "Benchmark_SuperTrend_EMA9_LongOnly", "cls": StrategyBenchmarkSuperTrend, "kwargs": {"strategy_id": "Bench_SuperTrend_Long", "direction_mode": "LONG_ONLY"}},
        {"id": "Benchmark_SuperTrend_EMA9_ShortOnly", "cls": StrategyBenchmarkSuperTrend, "kwargs": {"strategy_id": "Bench_SuperTrend_Short", "direction_mode": "SHORT_ONLY"}},
    ]

    comparison_rows = []
    reconciliation_rows = []
    all_trade_records = []
    monthly_rows = []
    regime_rows = []

    print("\nExecuting Comparative Backtests across all 15 configurations...")
    for cfg in configs:
        c_id = cfg["id"]
        cls = cfg["cls"]
        kwargs = cfg["kwargs"].copy()
        kwargs["is_end_ts"] = is_end_ts
        kwargs["val_end_ts"] = val_end_ts

        strat = cls(**kwargs)
        res = strat.run(df_1h)

        trades: List[StrategyTrade] = res["trades"]
        eq_curve: List[Dict[str, Any]] = res["equity_curve"]

        # Tag trades with entry market regime
        for t in trades:
            t_reg = regime_map.get(t.entry_timestamp, "NORMAL")
            all_trade_records.append({
                "trade_id": t.trade_id,
                "strategy_id": c_id,
                "symbol": t.symbol,
                "side": t.side,
                "partition": t.partition,
                "entry_timestamp": t.entry_timestamp,
                "exit_timestamp": t.exit_timestamp,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "contracts": t.contracts,
                "btc_size": t.btc_size,
                "margin_used": t.margin_used,
                "notional_exposure": t.notional_exposure,
                "leverage": t.leverage,
                "gross_pnl": t.gross_pnl,
                "entry_fee": t.entry_fee,
                "exit_fee": t.exit_fee,
                "funding_fee": t.funding_fee,
                "total_fees_funding": t.total_fees_funding,
                "net_pnl": t.net_pnl,
                "return_pct": t.return_pct,
                "exit_reason": t.exit_reason,
                "risk_dollars": t.risk_dollars,
                "risk_pct": t.risk_pct,
                "max_adverse_excursion_usdt": t.max_adverse_excursion_usdt,
                "max_adverse_excursion_pct": t.max_adverse_excursion_pct,
                "liquidation_price": t.liquidation_price,
                "entry_market_regime": t_reg,
                "reconciliation_check": round(t.gross_pnl - t.total_fees_funding - t.net_pnl, 4) == 0.0
            })

        # Save equity curve CSV
        eq_df = pd.DataFrame(eq_curve)
        eq_filename = os.path.join(EQUITY_DIR, f"{c_id}_equity_curve.csv")
        eq_df.to_csv(eq_filename, index=False)

        # Full Metrics
        full_m = calculate_metrics(trades, eq_curve, initial_capital=10000.0)

        # Partition Metrics
        is_trades = [t for t in trades if t.partition == "IN_SAMPLE"]
        val_trades = [t for t in trades if t.partition == "VALIDATION"]
        oos_trades = [t for t in trades if t.partition == "OUT_OF_SAMPLE"]

        is_m = calculate_metrics(is_trades, [], initial_capital=10000.0)
        val_m = calculate_metrics(val_trades, [], initial_capital=10000.0)
        oos_m = calculate_metrics(oos_trades, [], initial_capital=10000.0)

        # Directional breakdown
        long_trades = [t for t in trades if t.side == "LONG"]
        short_trades = [t for t in trades if t.side == "SHORT"]
        long_m = calculate_metrics(long_trades, [], initial_capital=10000.0)
        short_m = calculate_metrics(short_trades, [], initial_capital=10000.0)

        # Main Comparison Report Row
        comparison_rows.append({
            "config_id": c_id,
            "strategy_family": c_id.split("_")[1] if "Strategy" in c_id else "Benchmark",
            "direction_mode": kwargs.get("direction_mode", "COMBINED"),
            "total_trades": full_m["total_trades"],
            "win_rate_pct": full_m["win_rate_pct"],
            "gross_pnl": full_m["gross_pnl"],
            "fees_and_funding": full_m["fees_and_funding"],
            "net_pnl": full_m["net_pnl"],
            "net_return_pct": full_m["net_return_pct"],
            "profit_factor": full_m["profit_factor"],
            "expectancy_per_trade": full_m["expectancy_per_trade"],
            "max_drawdown_amount": full_m["max_drawdown_amount"],
            "max_drawdown_pct": full_m["max_drawdown_pct"],
            "max_daily_loss": full_m["max_daily_loss"],
            "avg_win": full_m["avg_win"],
            "avg_loss": full_m["avg_loss"],
            "win_loss_payoff": full_m["win_loss_payoff"],
            "max_consecutive_losses": full_m["max_consecutive_losses"],
            "exposure_pct": full_m["exposure_pct"],
            "turnover": full_m["turnover"],
            "is_trades": is_m["total_trades"],
            "is_win_rate_pct": is_m["win_rate_pct"],
            "is_net_pnl": is_m["net_pnl"],
            "is_profit_factor": is_m["profit_factor"],
            "is_expectancy": is_m["expectancy_per_trade"],
            "val_trades": val_m["total_trades"],
            "val_win_rate_pct": val_m["win_rate_pct"],
            "val_net_pnl": val_m["net_pnl"],
            "val_profit_factor": val_m["profit_factor"],
            "val_expectancy": val_m["expectancy_per_trade"],
            "oos_trades": oos_m["total_trades"],
            "oos_win_rate_pct": oos_m["win_rate_pct"],
            "oos_net_pnl": oos_m["net_pnl"],
            "oos_profit_factor": oos_m["profit_factor"],
            "oos_expectancy": oos_m["expectancy_per_trade"],
            "long_trades": long_m["total_trades"],
            "long_win_rate_pct": long_m["win_rate_pct"],
            "long_net_pnl": long_m["net_pnl"],
            "short_trades": short_m["total_trades"],
            "short_win_rate_pct": short_m["win_rate_pct"],
            "short_net_pnl": short_m["net_pnl"],
            "liquidation_events": res["liquidation_events"],
            "near_liquidation_events": res["near_liquidation_events"]
        })

        # Partition Reconciliation Row
        trade_count_reconciled = (is_m["total_trades"] + val_m["total_trades"] + oos_m["total_trades"]) == full_m["total_trades"]
        pnl_diff = abs(round(is_m["net_pnl"] + val_m["net_pnl"] + oos_m["net_pnl"], 2) - full_m["net_pnl"])
        pnl_reconciled = (pnl_diff <= 0.02)

        reconciliation_rows.append({
            "config_id": c_id,
            "total_trades": full_m["total_trades"],
            "is_trades": is_m["total_trades"],
            "val_trades": val_m["total_trades"],
            "oos_trades": oos_m["total_trades"],
            "trade_count_sum": is_m["total_trades"] + val_m["total_trades"] + oos_m["total_trades"],
            "trades_reconciled": trade_count_reconciled,
            "total_net_pnl": full_m["net_pnl"],
            "is_net_pnl": is_m["net_pnl"],
            "val_net_pnl": val_m["net_pnl"],
            "oos_net_pnl": oos_m["net_pnl"],
            "pnl_sum": round(is_m["net_pnl"] + val_m["net_pnl"] + oos_m["net_pnl"], 2),
            "pnl_reconciled": pnl_reconciled
        })

        # Monthly Performance Breakdown
        trade_months: Dict[str, List[StrategyTrade]] = {}
        for t in trades:
            m = t.exit_date[:7]  # YYYY-MM
            if m not in trade_months:
                trade_months[m] = []
            trade_months[m].append(t)

        for m_str in sorted(trade_months.keys()):
            m_trades = trade_months[m_str]
            m_metrics = calculate_metrics(m_trades, [])
            monthly_rows.append({
                "config_id": c_id,
                "year_month": m_str,
                "trades": m_metrics["total_trades"],
                "win_rate_pct": m_metrics["win_rate_pct"],
                "gross_pnl": m_metrics["gross_pnl"],
                "fees_and_funding": m_metrics["fees_and_funding"],
                "net_pnl": m_metrics["net_pnl"],
                "profit_factor": m_metrics["profit_factor"],
                "expectancy": m_metrics["expectancy_per_trade"]
            })

        # Market Regime Breakdown
        for reg_type in ["TRENDING", "SIDEWAYS", "HIGH_VOLATILITY", "NORMAL"]:
            reg_trades = [t for t in trades if regime_map.get(t.entry_timestamp, "NORMAL") == reg_type]
            reg_m = calculate_metrics(reg_trades, [])
            regime_rows.append({
                "config_id": c_id,
                "market_regime": reg_type,
                "trades": reg_m["total_trades"],
                "win_rate_pct": reg_m["win_rate_pct"],
                "gross_pnl": reg_m["gross_pnl"],
                "fees_and_funding": reg_m["fees_and_funding"],
                "net_pnl": reg_m["net_pnl"],
                "profit_factor": reg_m["profit_factor"],
                "expectancy": reg_m["expectancy_per_trade"]
            })

        print(f"  [{c_id}] Trades: {full_m['total_trades']}, WinRate: {full_m['win_rate_pct']}%, NetPnL: {full_m['net_pnl']} USDT, PF: {full_m['profit_factor']}, MDD: {full_m['max_drawdown_pct']}%, OOS PnL: {oos_m['net_pnl']} USDT")

    # 4. Execute Sensitivity Testing Suite (Section 6)
    print("\nExecuting Robustness and Sensitivity Testing Suite...")
    sensitivity_rows = []

    # A. Fee Sensitivity (0.05%, 0.075%, 0.10%)
    for fee in [0.0005, 0.00075, 0.0010]:
        for cfg_name, cls, base_kwargs in [
            ("Strategy_A_Donchian20", StrategyADonchian, {"donchian_period": 20, "direction_mode": "COMBINED"}),
            ("Strategy_B_MeanReversion", StrategyBMeanReversion, {"direction_mode": "COMBINED", "regime_filter_mode": "ADX_OR_CHOP"}),
            ("Strategy_C_TrendPullback", StrategyCTrendPullback, {"direction_mode": "COMBINED"})
        ]:
            kw = base_kwargs.copy()
            kw["strategy_id"] = f"{cfg_name}_fee_{fee*100:.3f}"
            kw["taker_fee_rate"] = fee
            kw["is_end_ts"] = is_end_ts
            kw["val_end_ts"] = val_end_ts
            s = cls(**kw)
            r = s.run(df_1h)
            m = calculate_metrics(r["trades"], r["equity_curve"])
            oos_t = [t for t in r["trades"] if t.partition == "OUT_OF_SAMPLE"]
            oos_m = calculate_metrics(oos_t, [])
            sensitivity_rows.append({
                "strategy": cfg_name,
                "sensitivity_type": "FEE_SENSITIVITY",
                "parameter_name": "taker_fee_rate",
                "parameter_value": f"{fee*100:.3f}%",
                "total_trades": m["total_trades"],
                "win_rate_pct": m["win_rate_pct"],
                "net_pnl": m["net_pnl"],
                "profit_factor": m["profit_factor"],
                "expectancy": m["expectancy_per_trade"],
                "max_drawdown_pct": m["max_drawdown_pct"],
                "oos_net_pnl": oos_m["net_pnl"],
                "oos_profit_factor": oos_m["profit_factor"],
                "oos_expectancy": oos_m["expectancy_per_trade"]
            })

    # B. Slippage Sensitivity (0.02%, 0.05%, 0.10%)
    for slip in [0.0002, 0.0005, 0.0010]:
        for cfg_name, cls, base_kwargs in [
            ("Strategy_A_Donchian20", StrategyADonchian, {"donchian_period": 20, "direction_mode": "COMBINED"}),
            ("Strategy_B_MeanReversion", StrategyBMeanReversion, {"direction_mode": "COMBINED", "regime_filter_mode": "ADX_OR_CHOP"}),
            ("Strategy_C_TrendPullback", StrategyCTrendPullback, {"direction_mode": "COMBINED"})
        ]:
            kw = base_kwargs.copy()
            kw["strategy_id"] = f"{cfg_name}_slip_{slip*100:.3f}"
            kw["slippage_pct"] = slip
            kw["is_end_ts"] = is_end_ts
            kw["val_end_ts"] = val_end_ts
            s = cls(**kw)
            r = s.run(df_1h)
            m = calculate_metrics(r["trades"], r["equity_curve"])
            oos_t = [t for t in r["trades"] if t.partition == "OUT_OF_SAMPLE"]
            oos_m = calculate_metrics(oos_t, [])
            sensitivity_rows.append({
                "strategy": cfg_name,
                "sensitivity_type": "SLIPPAGE_SENSITIVITY",
                "parameter_name": "slippage_pct",
                "parameter_value": f"{slip*100:.3f}%",
                "total_trades": m["total_trades"],
                "win_rate_pct": m["win_rate_pct"],
                "net_pnl": m["net_pnl"],
                "profit_factor": m["profit_factor"],
                "expectancy": m["expectancy_per_trade"],
                "max_drawdown_pct": m["max_drawdown_pct"],
                "oos_net_pnl": oos_m["net_pnl"],
                "oos_profit_factor": oos_m["profit_factor"],
                "oos_expectancy": oos_m["expectancy_per_trade"]
            })

    # C. Parameter Sensitivity around selected settings
    # Strategy A: ATR Mult (2.0, 2.5, 3.0) & Volume Ratio (1.0, 1.2)
    for mult in [2.0, 2.5, 3.0]:
        kw = {"strategy_id": f"StratA_ATR_{mult}", "donchian_period": 20, "atr_mult": mult, "is_end_ts": is_end_ts, "val_end_ts": val_end_ts}
        s = StrategyADonchian(**kw)
        r = s.run(df_1h)
        m = calculate_metrics(r["trades"], r["equity_curve"])
        oos_t = [t for t in r["trades"] if t.partition == "OUT_OF_SAMPLE"]
        oos_m = calculate_metrics(oos_t, [])
        sensitivity_rows.append({
            "strategy": "Strategy_A_Donchian20",
            "sensitivity_type": "PARAMETER_SENSITIVITY",
            "parameter_name": "atr_mult",
            "parameter_value": str(mult),
            "total_trades": m["total_trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pnl": m["net_pnl"],
            "profit_factor": m["profit_factor"],
            "expectancy": m["expectancy_per_trade"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "oos_net_pnl": oos_m["net_pnl"],
            "oos_profit_factor": oos_m["profit_factor"],
            "oos_expectancy": oos_m["expectancy_per_trade"]
        })

    # Strategy B: Bollinger Std (1.8, 2.0, 2.2), RSI Oversold (25, 30, 35), Regime Filters
    for std in [1.8, 2.0, 2.2]:
        kw = {"strategy_id": f"StratB_BB_std_{std}", "bb_std": std, "is_end_ts": is_end_ts, "val_end_ts": val_end_ts}
        s = StrategyBMeanReversion(**kw)
        r = s.run(df_1h)
        m = calculate_metrics(r["trades"], r["equity_curve"])
        oos_t = [t for t in r["trades"] if t.partition == "OUT_OF_SAMPLE"]
        oos_m = calculate_metrics(oos_t, [])
        sensitivity_rows.append({
            "strategy": "Strategy_B_MeanReversion",
            "sensitivity_type": "PARAMETER_SENSITIVITY",
            "parameter_name": "bb_std",
            "parameter_value": str(std),
            "total_trades": m["total_trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pnl": m["net_pnl"],
            "profit_factor": m["profit_factor"],
            "expectancy": m["expectancy_per_trade"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "oos_net_pnl": oos_m["net_pnl"],
            "oos_profit_factor": oos_m["profit_factor"],
            "oos_expectancy": oos_m["expectancy_per_trade"]
        })

    for r_mode in ["ADX_ONLY", "CHOP_ONLY", "ADX_OR_CHOP", "ADX_AND_CHOP"]:
        kw = {"strategy_id": f"StratB_Regime_{r_mode}", "regime_filter_mode": r_mode, "is_end_ts": is_end_ts, "val_end_ts": val_end_ts}
        s = StrategyBMeanReversion(**kw)
        r = s.run(df_1h)
        m = calculate_metrics(r["trades"], r["equity_curve"])
        oos_t = [t for t in r["trades"] if t.partition == "OUT_OF_SAMPLE"]
        oos_m = calculate_metrics(oos_t, [])
        sensitivity_rows.append({
            "strategy": "Strategy_B_MeanReversion",
            "sensitivity_type": "PARAMETER_SENSITIVITY",
            "parameter_name": "regime_filter_mode",
            "parameter_value": r_mode,
            "total_trades": m["total_trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pnl": m["net_pnl"],
            "profit_factor": m["profit_factor"],
            "expectancy": m["expectancy_per_trade"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "oos_net_pnl": oos_m["net_pnl"],
            "oos_profit_factor": oos_m["profit_factor"],
            "oos_expectancy": oos_m["expectancy_per_trade"]
        })

    # Strategy C: 1H EMA periods (15/45 vs 20/50), ATR Mult (1.5, 2.0, 2.5)
    for c_fast, c_slow in [(15, 45), (20, 50)]:
        kw = {"strategy_id": f"StratC_EMA_{c_fast}_{c_slow}", "ema_fast": c_fast, "ema_slow": c_slow, "is_end_ts": is_end_ts, "val_end_ts": val_end_ts}
        s = StrategyCTrendPullback(**kw)
        r = s.run(df_1h)
        m = calculate_metrics(r["trades"], r["equity_curve"])
        oos_t = [t for t in r["trades"] if t.partition == "OUT_OF_SAMPLE"]
        oos_m = calculate_metrics(oos_t, [])
        sensitivity_rows.append({
            "strategy": "Strategy_C_TrendPullback",
            "sensitivity_type": "PARAMETER_SENSITIVITY",
            "parameter_name": "ema_fast_slow",
            "parameter_value": f"{c_fast}/{c_slow}",
            "total_trades": m["total_trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pnl": m["net_pnl"],
            "profit_factor": m["profit_factor"],
            "expectancy": m["expectancy_per_trade"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "oos_net_pnl": oos_m["net_pnl"],
            "oos_profit_factor": oos_m["profit_factor"],
            "oos_expectancy": oos_m["expectancy_per_trade"]
        })

    # 5. Export All Deliverables
    print("\nWriting all Phase 5 CSV Deliverables...")
    df_comp = pd.DataFrame(comparison_rows)
    df_comp.to_csv("phase5_comparison_report.csv", index=False)
    print("  -> phase5_comparison_report.csv written.")

    df_recon = pd.DataFrame(reconciliation_rows)
    df_recon.to_csv("phase5_partition_reconciliation.csv", index=False)
    print("  -> phase5_partition_reconciliation.csv written.")

    df_trades = pd.DataFrame(all_trade_records)
    df_trades.to_csv("phase5_trade_by_trade_audit.csv", index=False)
    print(f"  -> phase5_trade_by_trade_audit.csv written ({len(df_trades)} total trades logged).")

    df_month = pd.DataFrame(monthly_rows)
    df_month.to_csv("phase5_monthly_performance.csv", index=False)
    print("  -> phase5_monthly_performance.csv written.")

    df_reg = pd.DataFrame(regime_rows)
    df_reg.to_csv("phase5_regime_robustness.csv", index=False)
    print("  -> phase5_regime_robustness.csv written.")

    df_sens = pd.DataFrame(sensitivity_rows)
    df_sens.to_csv("phase5_sensitivity_report.csv", index=False)
    print("  -> phase5_sensitivity_report.csv written.")

    print("\nPhase 5 Research and Comparative Backtesting Complete!")
    return df_comp


if __name__ == "__main__":
    run_all_phase5_research()
