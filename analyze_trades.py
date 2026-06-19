"""
analyze_trades.py
=================

Diagnostic: run the backtest, then dissect the 100 best and 100 worst trades to
figure out WHAT IS WRONG with the strategy. Prints leg-level expectancy, hit
rates, signal behavior, and a signal->outcome correlation so the defect is
identified from data, not assumed.

Run: python analyze_trades.py [--period 5y] [--tickers ...]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from backtest import run_backtest
from impact_calibration import DEFAULT_TICKERS


def _group_stats(df: pd.DataFrame, label: str) -> None:
    n = len(df)
    n_long = int((df["direction"] == "long").sum())
    n_short = int((df["direction"] == "short").sum())
    print(f"  {label} (n={n}):")
    print(f"    direction split     : {n_long} long / {n_short} short")
    print(f"    total pnl           : {df['pnl'].sum():+.4f}")
    print(f"    mean pnl/trade      : {df['pnl'].mean():+.5f}")
    print(f"    mean signal         : {df['signal'].mean():+.4f}")
    print(f"    mean asset hold ret : {df['asset_holding_ret'].mean():+.4f}")
    print(f"    mean holding days   : {df['holding_days'].mean():.1f}")


def _leg_stats(trades: pd.DataFrame, leg: str) -> dict:
    d = trades[trades["direction"] == leg]
    if d.empty:
        return {}
    hit = float((d["pnl"] > 0).mean())
    return {
        "n": len(d),
        "total_pnl": float(d["pnl"].sum()),
        "mean_pnl": float(d["pnl"].mean()),
        "hit_rate": hit,
        "mean_signal": float(d["signal"].mean()),
        "mean_asset_ret": float(d["asset_holding_ret"].mean()),
    }


def analyze(trades: pd.DataFrame) -> None:
    trades = trades.dropna(subset=["pnl", "signal"]).sort_values("pnl")
    n = len(trades)
    print("=" * 78)
    print("TRADE-LEVEL DIAGNOSIS")
    print("=" * 78)
    print(f"  total trades analyzed : {n}")

    k = min(100, n // 2)
    losers = trades.head(k)            # most negative pnl
    winners = trades.tail(k)           # most positive pnl
    print(f"  inspecting worst {k} and best {k} trades")
    print("-" * 78)
    _group_stats(winners, "WINNERS (best)")
    print()
    _group_stats(losers, "LOSERS (worst)")
    print("-" * 78)

    # leg-level expectancy across ALL trades (the real question: which leg pays?)
    print("  LEG EXPECTANCY (all trades):")
    for leg in ("long", "short"):
        s = _leg_stats(trades, leg)
        if not s:
            continue
        print(f"    {leg:>5}: n={s['n']:>4}  total_pnl={s['total_pnl']:+.4f}  "
              f"mean={s['mean_pnl']:+.5f}  hit={s['hit_rate']:.1%}  "
              f"mean_signal={s['mean_signal']:+.3f}  "
              f"mean_asset_ret={s['mean_asset_ret']:+.3f}")
    print("-" * 78)

    # Does the momentum signal actually predict the next-period return?
    # (cross-sectional: high signal should -> high asset_holding_ret if momentum
    #  persists; a NEGATIVE correlation means these names mean-REVERT and the
    #  whole long-winners/short-losers premise is backwards for this universe.)
    corr = trades[["signal", "asset_holding_ret"]].corr().iloc[0, 1]
    print(f"  signal -> next-period asset return correlation : {corr:+.3f}")
    if corr < 0:
        print("    => NEGATIVE: high-momentum names UNDERPERFORM next period in this")
        print("       universe (mean reversion). Long-winners/short-losers is backwards.")
    else:
        print("    => POSITIVE: momentum persists (long-winners/short-losers is the")
        print("       right sign); look elsewhere (e.g. one leg dragging) for the defect.")
    print("-" * 78)

    # Net contribution by leg, to state the headline finding plainly.
    long_pnl = trades.loc[trades.direction == "long", "pnl"].sum()
    short_pnl = trades.loc[trades.direction == "short", "pnl"].sum()
    print(f"  NET pnl by leg: long {long_pnl:+.4f} | short {short_pnl:+.4f} | "
          f"total {long_pnl + short_pnl:+.4f}")
    print("=" * 78)
    return {"corr": corr, "long_pnl": long_pnl, "short_pnl": short_pnl}


def main(argv=None):
    p = argparse.ArgumentParser(description="Diagnose the momentum strategy via trades.")
    p.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    p.add_argument("--period", default="5y")
    p.add_argument("--bt-lookback", type=int, default=252)
    p.add_argument("--bt-skip", type=int, default=21)
    p.add_argument("--bt-rebalance-days", type=int, default=21)
    p.add_argument("--bt-quantile", type=float, default=0.2)
    p.add_argument("--long-only", action="store_true",
                   help="Analyze the FIXED long-only book instead of long-short.")
    args = p.parse_args(argv)

    bt = run_backtest(
        tickers=args.tickers, period=args.period,
        lookback=args.bt_lookback, skip=args.bt_skip,
        rebalance_days=args.bt_rebalance_days, quantile=args.bt_quantile,
        long_only=args.long_only, print_summary=True,
    )
    print()
    analyze(bt.trades)


if __name__ == "__main__":
    main()
