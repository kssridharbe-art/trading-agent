# Phase 6: Donchian 20 Live-Market Paper Validation Report

**Generated:** 2026-11-30 14:45:24 UTC  
**Validation Decision:** `INCUBATING`  
**Safety Invariant:** `live_trading_authorized = False`  

> Validation in progress (0.0/90.0 days, 0/30 trades). Continue paper trading without parameter changes.

## 1. Execution & Account Summary
| Metric | Value | Phase 5 Benchmark (24M) |
| :--- | :---: | :---: |
| **Signals Generated / Accepted** | 0 / 0 | — |
| **Rejected / Missed Entries** | 0 / 0 | — |
| **Completed Trades (Long / Short)** | 0 (0 / 0) | 141 (70 / 71) |
| **Win Rate** | 0.0% | 31.91% |
| **Profit Factor** | 0.0 | 1.36 |
| **Expectancy Per Trade** | 0.0 USDT | 4.19 USDT |
| **Gross P&L** | 0 USDT | +1,072.07 USDT |
| **Net P&L** | 0 USDT | +590.66 USDT |
| **Total Fees / Funding / Slippage / Spread** | $0 / $0 / $0 / $0 | $481.41 combined |
| **Average Win / Average Loss** | $0.0 / $0.0 | — |
| **Max Drawdown** | 0.0% | 6.71% |
| **Max Daily Loss** | $0.0 | $108.97 |
| **Open Unrealized P&L** | $0.0 | — |
| **Avg Execution Discrepancy / Delay** | $0.0 / 0.0 ms | — |

## 2. Section 7 Evaluation Checklist
| Criterion | Status | Observed Value | Required Threshold |
| :--- | :---: | :---: | :---: |
| duration_90_days | PENDING/FAIL | 0.0 | >= 90.0 days |
| sample_30_trades | PENDING/FAIL | 0 | >= 30 trades |
| positive_expectancy | PENDING/FAIL | 0.0 | > 0.00 USDT |
| profit_factor_gt_1_20 | PENDING/FAIL | 0.0 | > 1.20 |
| max_drawdown_within_15pct | PASS | 0.0 | <= 15.0% |
| zero_risk_control_failures | PASS | 0 | == 0 |
| realistic_execution_costs | PASS | 0 | > 0 cost modeled |