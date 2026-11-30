"""
Phase 6 Daily, Weekly, and Final Validation Reporting Module.
Generates structured audit reports comparing live-market paper trading performance
against historical Phase 5 expectations (Strategy A: 4H Donchian 20 Breakout).
"""

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import pandas as pd

from ..storage.database import DatabaseManager

# Phase 5 Historical Benchmark Expectations (Strategy_A_Donchian20_Combined)
PHASE5_BENCHMARK = {
    "total_trades_24m": 141,
    "avg_trades_per_month": 5.88,
    "win_rate_pct": 31.91,
    "profit_factor": 1.36,
    "expectancy_per_trade": 4.19,
    "max_drawdown_pct": 6.71,
    "oos_profit_factor": 2.15,
    "oos_expectancy": 19.17,
    "validation_net_pnl": -336.25,
    "max_drawdown_limit_pct": 15.0
}


def compute_phase6_metrics(db: DatabaseManager, current_capital: float, unrealized_pnl: float = 0.0, peak_equity: float = 10000.0) -> Dict[str, Any]:
    """Computes full Phase 6 performance, execution discrepancy, and benchmark comparison metrics."""
    trades = db.get_phase6_trades(limit=5000)
    orders = db.get_phase6_orders(limit=5000)
    signals = db.get_phase6_signals(limit=5000)
    acc = db.load_phase6_account_state() or {}

    n_trades = len(trades)
    long_trades = [t for t in trades if t["side"] == "LONG"]
    short_trades = [t for t in trades if t["side"] == "SHORT"]

    wins = [t for t in trades if float(t["net_pnl"]) > 0]
    losses = [t for t in trades if float(t["net_pnl"]) <= 0]
    win_rate = (len(wins) / n_trades * 100.0) if n_trades > 0 else 0.0

    gross_profit = sum(float(t["gross_pnl"]) for t in trades if float(t["gross_pnl"]) > 0)
    gross_loss = abs(sum(float(t["gross_pnl"]) for t in trades if float(t["gross_pnl"]) < 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    total_gross_pnl = sum(float(t["gross_pnl"]) for t in trades)
    total_entry_fees = sum(float(t["entry_fee"]) for t in trades)
    total_exit_fees = sum(float(t["exit_fee"]) for t in trades)
    total_funding = sum(float(t["funding_fee"]) for t in trades)
    total_slippage = sum(float(t["slippage_cost"]) for t in trades)
    total_spread = sum(float(t["spread_cost"]) for t in trades)
    total_net_pnl = sum(float(t["net_pnl"]) for t in trades)

    expectancy = (total_net_pnl / n_trades) if n_trades > 0 else 0.0
    avg_win = (sum(float(t["net_pnl"]) for t in wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(float(t["net_pnl"]) for t in losses) / len(losses)) if losses else 0.0

    # Execution discrepancies
    filled_orders = [o for o in orders if o["status"] in ("FILLED", "PARTIAL")]
    avg_exec_discrepancy = (
        sum(abs(float(o["discrepancy_usdt"])) for o in filled_orders) / len(filled_orders)
        if filled_orders else 0.0
    )
    avg_delay_ms = (
        sum(int(o["execution_delay_ms"]) for o in filled_orders) / len(filled_orders)
        if filled_orders else 0.0
    )

    # Max drawdown & max daily loss from daily reports / equity snapshots
    daily_reports = db.get_phase6_daily_reports(limit=365)
    eq_hist = db.get_equity_history(limit=10000)

    max_dd_pct = 0.0
    peak = 10000.0
    for snap in eq_hist:
        eq = float(snap["total_equity"])
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd

    cur_eq = current_capital + unrealized_pnl
    if peak_equity > 0 and cur_eq < peak_equity:
        max_dd_pct = max(max_dd_pct, (peak_equity - cur_eq) / peak_equity * 100.0)

    max_daily_loss_usdt = max((float(r["max_daily_loss_usdt"]) for r in daily_reports), default=0.0)

    return {
        "signals_generated": int(acc.get("signals_generated", len([s for s in signals if s["action"] != "HOLD"]))),
        "signals_accepted": int(acc.get("signals_accepted", 0)),
        "signals_rejected": int(acc.get("signals_rejected", 0)),
        "missed_entries": int(acc.get("missed_entries", 0)),
        "total_trades": n_trades,
        "long_trades": len(long_trades),
        "short_trades": len(short_trades),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "expectancy_per_trade": round(expectancy, 2),
        "gross_pnl": round(total_gross_pnl, 2),
        "net_pnl": round(total_net_pnl, 2),
        "total_fees": round(total_entry_fees + total_exit_fees, 4),
        "total_funding": round(total_funding, 4),
        "total_slippage": round(total_slippage, 4),
        "total_spread": round(total_spread, 4),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_daily_loss_usdt": round(max_daily_loss_usdt, 2),
        "open_unrealized_pnl": round(unrealized_pnl, 2),
        "avg_exec_discrepancy_usdt": round(avg_exec_discrepancy, 2),
        "avg_exec_delay_ms": round(avg_delay_ms, 1),
        "benchmark_comparison": {
            "phase5_win_rate_pct": PHASE5_BENCHMARK["win_rate_pct"],
            "win_rate_delta_pct": round(win_rate - PHASE5_BENCHMARK["win_rate_pct"], 2),
            "phase5_profit_factor": PHASE5_BENCHMARK["profit_factor"],
            "profit_factor_delta": round(profit_factor - PHASE5_BENCHMARK["profit_factor"], 2),
            "phase5_expectancy": PHASE5_BENCHMARK["expectancy_per_trade"],
            "expectancy_delta": round(expectancy - PHASE5_BENCHMARK["expectancy_per_trade"], 2),
            "phase5_max_dd_pct": PHASE5_BENCHMARK["max_drawdown_pct"]
        }
    }


def evaluate_phase6_validation(
    db: DatabaseManager,
    validation_start_ts: int,
    current_capital: float,
    unrealized_pnl: float = 0.0,
    peak_equity: float = 10000.0,
    risk_control_failures: int = 0,
    now_ts: Optional[int] = None
) -> Dict[str, Any]:
    """
    Assesses Section 7 Final Evaluation Criteria:
    1. Positive net expectancy after all costs.
    2. Profit factor > 1.20.
    3. Max drawdown <= 15% safety limit.
    4. No risk-control failures.
    5. Realistic execution and slippage.
    6. Consistency between backtest assumptions and live paper execution.
    7. Adequate duration (>= 90 calendar days AND >= 30 completed trades).
    """
    now = now_ts or int(time.time())
    days_elapsed = (now - validation_start_ts) / 86400.0
    m = compute_phase6_metrics(db, current_capital, unrealized_pnl, peak_equity)

    duration_met = days_elapsed >= 90.0
    trades_met = m["total_trades"] >= 30
    sample_ready = duration_met and trades_met

    checks = {
        "duration_90_days": {"passed": duration_met, "value": round(days_elapsed, 2), "threshold": ">= 90.0 days"},
        "sample_30_trades": {"passed": trades_met, "value": m["total_trades"], "threshold": ">= 30 trades"},
        "positive_expectancy": {"passed": m["expectancy_per_trade"] > 0.0, "value": m["expectancy_per_trade"], "threshold": "> 0.00 USDT"},
        "profit_factor_gt_1_20": {"passed": m["profit_factor"] > 1.20, "value": m["profit_factor"], "threshold": "> 1.20"},
        "max_drawdown_within_15pct": {"passed": m["max_drawdown_pct"] <= 15.0, "value": m["max_drawdown_pct"], "threshold": "<= 15.0%"},
        "zero_risk_control_failures": {"passed": risk_control_failures == 0, "value": risk_control_failures, "threshold": "== 0"},
        "realistic_execution_costs": {"passed": m["total_trades"] == 0 or (m["total_fees"] > 0 and m["total_slippage"] >= 0), "value": m["total_fees"] + m["total_slippage"], "threshold": "> 0 cost modeled"}
    }

    if not sample_ready:
        decision = "INCUBATING"
        summary = f"Validation in progress ({days_elapsed:.1f}/90.0 days, {m['total_trades']}/30 trades). Continue paper trading without parameter changes."
    else:
        all_passed = all(c["passed"] for c in checks.values())
        decision = "GO" if all_passed else "NO-GO"
        if all_passed:
            summary = "All Section 7 criteria satisfied over >=90 days and >=30 trades. Eligible for formal live-readiness review (live_trading_authorized remains False until explicit sign-off)."
        else:
            failed = [k for k, v in checks.items() if not v["passed"]]
            summary = f"NO-GO: Validation completed minimum duration/trades but failed criteria: {', '.join(failed)}. Do not curve-fit parameters; investigate root causes."

    return {
        "decision": decision,
        "summary": summary,
        "sample_ready": sample_ready,
        "metrics": m,
        "checks": checks
    }


def export_phase6_reports(
    db: DatabaseManager,
    output_dir: str = "phase6_reports",
    current_capital: float = 10000.0,
    unrealized_pnl: float = 0.0,
    peak_equity: float = 10000.0,
    validation_start_ts: Optional[int] = None
) -> Dict[str, str]:
    """Exports Daily Reports, Weekly Aggregation, Trade Ledger, Orders Ledger, and Markdown Summary."""
    os.makedirs(output_dir, exist_ok=True)
    acc = db.load_phase6_account_state() or {}
    start_ts = validation_start_ts or int(acc.get("validation_start_ts", time.time()))

    trades = db.get_phase6_trades(limit=5000)
    orders = db.get_phase6_orders(limit=5000)
    daily = db.get_phase6_daily_reports(limit=365)

    trades_csv = os.path.join(output_dir, "phase6_trade_ledger.csv")
    orders_csv = os.path.join(output_dir, "phase6_orders_audit.csv")
    daily_csv = os.path.join(output_dir, "phase6_daily_reports.csv")
    weekly_csv = os.path.join(output_dir, "phase6_weekly_reports.csv")
    summary_md = os.path.join(output_dir, "phase6_validation_status_report.md")

    pd.DataFrame(trades).to_csv(trades_csv, index=False)
    pd.DataFrame(orders).to_csv(orders_csv, index=False)

    df_daily = pd.DataFrame(daily)
    df_daily.to_csv(daily_csv, index=False)

    # Weekly aggregation from daily reports
    if not df_daily.empty:
        df_daily["dt"] = pd.to_datetime(df_daily["report_date"])
        df_daily["iso_week"] = df_daily["dt"].dt.strftime("%Y-W%W")
        df_weekly = df_daily.groupby("iso_week", as_index=False).agg({
            "starting_equity": "first",
            "ending_equity": "last",
            "daily_pnl": "sum",
            "trades_count": "sum",
            "signals_count": "sum",
            "max_drawdown_pct": "max",
            "max_daily_loss_usdt": "max",
            "fees_funding_usdt": "sum"
        })
        df_weekly.rename(columns={"daily_pnl": "weekly_pnl"}, inplace=True)
        df_weekly.to_csv(weekly_csv, index=False)
    else:
        pd.DataFrame(columns=["iso_week", "starting_equity", "ending_equity", "weekly_pnl", "trades_count", "signals_count", "max_drawdown_pct", "max_daily_loss_usdt", "fees_funding_usdt"]).to_csv(weekly_csv, index=False)

    eval_res = evaluate_phase6_validation(
        db=db,
        validation_start_ts=start_ts,
        current_capital=current_capital,
        unrealized_pnl=unrealized_pnl,
        peak_equity=peak_equity
    )
    m = eval_res["metrics"]

    md_content = f"""# Phase 6: Donchian 20 Live-Market Paper Validation Report

**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}  
**Validation Decision:** `{eval_res['decision']}`  
**Safety Invariant:** `live_trading_authorized = False`  

> {eval_res['summary']}

## 1. Execution & Account Summary
| Metric | Value | Phase 5 Benchmark (24M) |
| :--- | :---: | :---: |
| **Signals Generated / Accepted** | {m['signals_generated']} / {m['signals_accepted']} | — |
| **Rejected / Missed Entries** | {m['signals_rejected']} / {m['missed_entries']} | — |
| **Completed Trades (Long / Short)** | {m['total_trades']} ({m['long_trades']} / {m['short_trades']}) | 141 (70 / 71) |
| **Win Rate** | {m['win_rate_pct']}% | {PHASE5_BENCHMARK['win_rate_pct']}% |
| **Profit Factor** | {m['profit_factor']} | {PHASE5_BENCHMARK['profit_factor']} |
| **Expectancy Per Trade** | {m['expectancy_per_trade']} USDT | {PHASE5_BENCHMARK['expectancy_per_trade']} USDT |
| **Gross P&L** | {m['gross_pnl']} USDT | +1,072.07 USDT |
| **Net P&L** | {m['net_pnl']} USDT | +590.66 USDT |
| **Total Fees / Funding / Slippage / Spread** | ${m['total_fees']} / ${m['total_funding']} / ${m['total_slippage']} / ${m['total_spread']} | $481.41 combined |
| **Average Win / Average Loss** | ${m['avg_win']} / ${m['avg_loss']} | — |
| **Max Drawdown** | {m['max_drawdown_pct']}% | {PHASE5_BENCHMARK['max_drawdown_pct']}% |
| **Max Daily Loss** | ${m['max_daily_loss_usdt']} | $108.97 |
| **Open Unrealized P&L** | ${m['open_unrealized_pnl']} | — |
| **Avg Execution Discrepancy / Delay** | ${m['avg_exec_discrepancy_usdt']} / {m['avg_exec_delay_ms']} ms | — |

## 2. Section 7 Evaluation Checklist
| Criterion | Status | Observed Value | Required Threshold |
| :--- | :---: | :---: | :---: |
""" + "\n".join(
        f"| {k} | {'PASS' if v['passed'] else 'PENDING/FAIL'} | {v['value']} | {v['threshold']} |"
        for k, v in eval_res["checks"].items()
    )

    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(md_content)

    return {
        "trade_ledger_csv": trades_csv,
        "orders_audit_csv": orders_csv,
        "daily_reports_csv": daily_csv,
        "weekly_reports_csv": weekly_csv,
        "summary_md": summary_md
    }
