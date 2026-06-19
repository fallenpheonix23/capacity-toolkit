"""
plots.py
========

Plotting helpers for the capacity toolkit. Visual polish is deliberately a
LOWER priority than cost-accounting correctness; these charts are diagnostic.

All functions accept an output directory and save PNGs; none call plt.show() so
the toolkit runs headless. Uses a non-interactive backend.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless; must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np

from capacity_model import CapacityCurve
from impact_calibration import CalibrationResult
from multi_strategy import CombinedCapacityResult
from backtest import BacktestResult


def plot_calibration_fit(result: CalibrationResult, outdir: str) -> str:
    """Log-log scatter of the impact proxy vs participation, with the fitted
    line and R^2 annotated."""
    fig, ax = plt.subplots(figsize=(7, 5))
    # subsample points for a readable scatter if very dense
    x, y = result.log_x, result.log_y
    if len(x) > 8000:
        idx = np.random.default_rng(0).choice(len(x), 8000, replace=False)
        x, y = x[idx], y[idx]
    ax.scatter(x, y, s=4, alpha=0.15, color="#4c72b0", label="ticker-days")

    xs = np.linspace(result.log_x.min(), result.log_x.max(), 100)
    ys = result.intercept + result.alpha * xs
    ax.plot(xs, ys, color="#c44e52", lw=2,
            label=f"fit: log(impact) = {result.intercept:.3f} + {result.alpha:.3f}·log(part.)")

    ax.set_xlabel("log( volume / trailing-avg volume )  [participation proxy]")
    ax.set_ylabel(f"log( impact proxy: {result.impact_proxy} )")
    ax.set_title("Impact calibration (PROXY, not real fills)\n"
                 f"eta={result.eta:.5f} ({result.eta*1e4:.1f} bps), "
                 f"alpha={result.alpha:.3f}, R²={result.r_squared:.3f}")
    ax.legend(loc="best", fontsize=8)
    ax.text(0.01, 0.01, "PROXY CALIBRATION — volatility-vs-volume, not executed fills",
            transform=ax.transAxes, fontsize=7, color="gray")
    fig.tight_layout()
    path = os.path.join(outdir, "calibration_fit.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_backtest(result: BacktestResult, outdir: str) -> str:
    """Equity curve (top) and drawdown (bottom) of the gross backtest, with the
    headline Sharpe / return / vol annotated."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    eq = result.equity_curve
    ax1.plot(eq.index, eq.values, color="#4c72b0", lw=1.6)
    ax1.set_ylabel("Equity (growth of 1)")
    ax1.set_title(
        "Strategy backtest (GROSS of impact)\n"
        f"ann.return {result.ann_return:.1%} (geo) / {result.ann_return_arith:.1%} (arith), "
        f"ann.std {result.ann_volatility:.1%}, Sharpe {result.sharpe:.2f}, "
        f"maxDD {result.max_drawdown:.1%}"
    )

    running_max = eq.cummax()
    dd = eq / running_max - 1.0
    ax2.fill_between(dd.index, dd.values, 0.0, color="#c44e52", alpha=0.5)
    ax2.set_ylabel("Drawdown")
    ax2.set_xlabel("Date")

    ax1.text(0.01, 0.02, "zero-impact / paper returns; capacity model adds impact drag",
             transform=ax1.transAxes, fontsize=7, color="gray")
    fig.tight_layout()
    path = os.path.join(outdir, "backtest_equity.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_ir_vs_aum(curve: CapacityCurve, outdir: str) -> str:
    """IR / liquidity-adjusted Sharpe vs AUM (log-x), with capacity marked."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(curve.aum_grid, curve.ir, color="#4c72b0", lw=2, label="IR = liq-adj Sharpe")
    ax.axhline(curve.ir_zero, ls=":", color="gray", label=f"IR(AUM→0) = {curve.ir_zero:.2f}")
    ax.axhline(0.5 * curve.ir_zero, ls="--", color="#c44e52",
               label=f"50% threshold = {0.5*curve.ir_zero:.2f}")
    if not np.isnan(curve.capacity_aum):
        ax.axvline(curve.capacity_aum, ls="--", color="#55a868",
                   label=f"capacity = ${curve.capacity_aum:,.0f}")
    ax.set_xscale("log")
    ax.set_xlabel("AUM (USD, log scale)")
    ax.set_ylabel("Information ratio / liquidity-adjusted Sharpe")
    ax.set_title("IR vs AUM  (50%-IR capacity convention)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = os.path.join(outdir, "ir_vs_aum.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_impact_cost_vs_aum(curve: CapacityCurve, outdir: str) -> str:
    """Impact cost vs AUM: annual drag in bps (left axis) and $ annual drag
    (right axis)."""
    fig, ax1 = plt.subplots(figsize=(7, 5))
    drag_bps = curve.impact_drag * 1e4
    drag_usd = curve.impact_drag * curve.aum_grid

    ax1.plot(curve.aum_grid, drag_bps, color="#c44e52", lw=2)
    ax1.set_xscale("log")
    ax1.set_xlabel("AUM (USD, log scale)")
    ax1.set_ylabel("Annual impact drag (bps of AUM)", color="#c44e52")
    ax1.tick_params(axis="y", labelcolor="#c44e52")

    ax2 = ax1.twinx()
    ax2.plot(curve.aum_grid, drag_usd, color="#4c72b0", lw=2, ls="--")
    ax2.set_yscale("log")
    ax2.set_ylabel("Annual impact drag (USD/yr, log)", color="#4c72b0")
    ax2.tick_params(axis="y", labelcolor="#4c72b0")

    ax1.set_title("Impact cost vs AUM  (bps and $ annual drag)")
    fig.tight_layout()
    path = os.path.join(outdir, "impact_cost_vs_aum.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_liq_sharpe_vs_aum(curve: CapacityCurve, outdir: str) -> str:
    """Liquidity-adjusted Sharpe vs AUM (log-x). Same series as IR (no benchmark
    distinction) but plotted on its own for the requested chart set."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(curve.aum_grid, curve.liq_sharpe, color="#8172b3", lw=2)
    ax.axhline(curve.ir_zero, ls=":", color="gray",
               label=f"gross Sharpe = {curve.ir_zero:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("AUM (USD, log scale)")
    ax.set_ylabel("Liquidity-adjusted Sharpe")
    ax.set_title("Liquidity-adjusted Sharpe vs AUM")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = os.path.join(outdir, "liq_sharpe_vs_aum.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_multi_strategy(results: list[CombinedCapacityResult], outdir: str) -> str:
    """Combined capacity vs sum-of-standalone across correlation scenarios.

    Left panel: combined IR curves vs combined AUM for each rho.
    Right panel: bar chart of combined capacity per rho vs the (rho-independent)
    sum-of-standalone reference line.
    """
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 5))

    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]
    for r, c in zip(results, colors):
        absf = ('>grid' if np.isnan(r.combined_capacity_at_floor)
                else f'${r.combined_capacity_at_floor/1e6:,.0f}M')
        axl.plot(r.aum_grid, r.combined_ir, lw=2, color=c,
                 label=f"ρ={r.correlation:.2f} (abs-floor cap {absf})")
    floor = results[0].ir_floor if results else float("nan")
    if results and not np.isnan(floor):
        axl.axhline(floor, ls="--", color="black",
                    label=f"absolute IR floor = {floor:.2f} (fixed across ρ)")
    axl.set_xscale("log")
    axl.set_xlabel("Combined AUM (USD, log scale)")
    axl.set_ylabel("Combined IR")
    axl.set_title("Combined IR vs AUM by correlation\n"
                  "lower ρ lifts IR -> crosses FIXED floor at higher AUM\n"
                  "(impact NOT diversified; only TE is)")
    axl.legend(loc="best", fontsize=8)

    # Right panel uses the ABSOLUTE-FLOOR capacity because the relative 50%-IR
    # capacity is correlation-invariant (would be a flat, uninformative bar).
    rhos = [r.correlation for r in results]
    caps = [r.combined_capacity_at_floor for r in results]
    caps_plot = [c if not np.isnan(c) else results[0].aum_grid[-1] for c in caps]
    bars = axr.bar([f"ρ={r:.2f}" for r in rhos], np.array(caps_plot) / 1e6,
                   color=colors[:len(rhos)])
    if results:
        sum_sa = results[0].sum_of_standalone / 1e6
        axr.axhline(sum_sa, ls="--", color="black",
                    label=f"sum of standalone = ${sum_sa:,.0f}M")
        rel = results[0].combined_capacity
        if not np.isnan(rel):
            axr.axhline(rel / 1e6, ls=":", color="gray",
                        label=f"50%-IR relative (ρ-invariant) = ${rel/1e6:,.0f}M")
    axr.set_ylabel("Combined capacity (USD millions)")
    axr.set_title("Abs-floor combined capacity vs ρ\n(vs sum-of-standalone)")
    axr.legend(loc="best", fontsize=8)
    for b, c in zip(bars, caps):
        label = ">grid" if np.isnan(c) else f"${c/1e6:,.0f}M"
        axr.text(b.get_x() + b.get_width() / 2, b.get_height(), label,
                 ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    path = os.path.join(outdir, "multi_strategy_capacity.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
