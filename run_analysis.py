"""
run_analysis.py
===============

Wire the capacity toolkit together: calibrate impact from a proxy, build the
single-strategy capacity curve, run the multi-strategy combination across
correlation scenarios, save plots, and print a final summary block.

Designed so a REAL strategy's actual numbers (Sharpe, turnover, holding period,
num positions, ADV) drop in via CLI args or via run_full_analysis(...) -- you
should never need to edit internals to test a different strategy.

Examples
--------
# default demo (50 liquid S&P 500 names, generic strategy params):
    python run_analysis.py

# a real strategy: your own universe + your own measured params:
    python run_analysis.py \
        --tickers AAPL MSFT NVDA AMZN GOOGL \
        --annual-alpha 0.12 --annual-sharpe 1.6 \
        --annual-turnover 25 --num-positions 40 --holding-days 10 \
        --adv-usd 3e8 --correlations 0.1 0.4 0.7 \
        --aum-min 1e6 --aum-max 2e10

# offline / no network: skip yfinance and supply eta/alpha directly:
    python run_analysis.py --eta 0.02 --alpha 0.5 --skip-calibration
"""

from __future__ import annotations

import argparse
import dataclasses
import os

import numpy as np

from impact_calibration import (
    DEFAULT_TICKERS,
    PROXY_CAVEAT,
    calibrate_impact,
    print_calibration_summary,
    download_ohlcv,
)
from backtest import run_backtest
from capacity_model import (
    build_capacity_curve,
    print_capacity_summary,
    liquidity_adjusted_sharpe_at,
)
from multi_strategy import (
    combined_capacity,
    default_three_strategies,
    print_multi_strategy_summary,
)
import plots


# Generic fallback strategy params, used only when neither a backtest nor an
# explicit override supplies a value (e.g. fully offline demo).
_FALLBACK = dict(
    annual_alpha=0.08, annual_sharpe=1.2, annual_turnover=252 / 20,
    avg_num_positions=50.0, avg_holding_period_days=20.0, adv_usd=2e8,
)


def run_full_analysis(
    *,
    tickers=DEFAULT_TICKERS,
    period: str = "2y",
    impact_proxy: str = "range",
    adv_window: int = 20,
    # strategy params: None => derive from backtest if available, else _FALLBACK.
    # Pass a number to OVERRIDE the backtest/fallback for that single param.
    annual_alpha: float | None = None,
    annual_sharpe: float | None = None,
    annual_turnover: float | None = None,
    avg_num_positions: float | None = None,
    avg_holding_period_days: float | None = None,
    adv_usd: float | None = None,
    position_weight: float = 1.0,
    # backtest controls
    run_bt: bool = True,
    bt_lookback: int = 252,
    bt_skip: int = 21,
    bt_rebalance_days: int = 21,
    bt_quantile: float = 0.2,
    long_only: bool = True,   # FIXED strategy: short leg removed (see analyze_trades.py)
    risk_free_rate: float = 0.0,
    # grid + scenarios
    aum_min: float = 1e6,
    aum_max: float = 1e10,
    n_points: int = 80,
    correlations=(0.1, 0.4, 0.7),
    # calibration override / offline mode
    eta: float | None = None,
    alpha: float | None = None,
    skip_calibration: bool = False,
    outdir: str = "outputs",
    make_plots: bool = True,
):
    """End-to-end run. Returns a dict of the key result objects.

    Strategy stats (annualized return, std dev, Sharpe) and the structural
    params (turnover, #positions, holding period, ADV) are MEASURED by the
    backtest (backtest.py) and fed into the capacity model. Any of those params
    passed explicitly (not None) OVERRIDES the backtest value -- so a real
    strategy can inject its own measured numbers without editing internals.

    Units (all explicit; see capacity_model docstrings):
      annual_alpha            decimal/yr (0.08 = 8%)   [== backtest ann. return]
      annual_sharpe           dimensionless gross Sharpe
      annual_turnover         ROUND TRIPS / year
      avg_num_positions       count
      avg_holding_period_days trading days
      adv_usd                 USD average daily dollar volume PER NAME
      position_weight         fraction of AUM per position slot
    """
    os.makedirs(outdir, exist_ok=True)

    # ----- 0. data download (shared by backtest + calibration) ------------ #
    shared_data = None
    offline = skip_calibration or (eta is not None and alpha is not None)
    if not offline or run_bt:
        if not offline:
            shared_data = download_ohlcv(tickers, period=period)

    # ----- 1. calibration (proxy) ----------------------------------------- #
    calib = None
    if offline:
        if eta is None or alpha is None:
            raise ValueError("--skip-calibration requires both --eta and --alpha.")
        fitted_eta, fitted_alpha = float(eta), float(alpha)
        print("=" * 78)
        print("IMPACT CALIBRATION SKIPPED — using user-supplied eta/alpha")
        print(f"  eta={fitted_eta:.6f}, alpha={fitted_alpha:.4f}")
        print("-" * 78)
        for line in PROXY_CAVEAT.splitlines():
            print("  " + line)
        print("=" * 78)
    else:
        calib = calibrate_impact(
            tickers=tickers, period=period, impact_proxy=impact_proxy,
            adv_window=adv_window, print_caveat=True, data=shared_data,
        )
        fitted_eta, fitted_alpha = calib.eta, calib.alpha
        if eta is not None:
            fitted_eta = float(eta)
        if alpha is not None:
            fitted_alpha = float(alpha)

    # ----- 1b. backtest: MEASURE strategy stats & structural params -------- #
    bt = None
    if run_bt and not offline:
        print()
        bt = run_backtest(
            tickers=tickers, period=period, data=shared_data,
            lookback=bt_lookback, skip=bt_skip, rebalance_days=bt_rebalance_days,
            quantile=bt_quantile, long_only=long_only,
            risk_free_rate=risk_free_rate, print_summary=True,
        )
    elif run_bt and offline:
        print("\n[backtest skipped: offline mode has no price data]")

    # Resolve final strategy params: explicit override > backtest > fallback.
    # (Careful: do NOT use `x or fallback` -- a legitimate 0.0/negative backtest
    # value is falsy and would be wrongly replaced.)
    def _resolve(explicit, bt_value, fallback):
        if explicit is not None:
            return float(explicit)
        if bt_value is not None:
            return float(bt_value)
        return float(fallback)

    # Use the ARITHMETIC annualized return as alpha for capacity: the capacity
    # model backs out tracking_error = alpha/Sharpe, and Sharpe's numerator is
    # the arithmetic return, so this makes implied TE == measured volatility
    # exactly. (The geometric return is still the headline figure reported to
    # the user; it just isn't the one that must reconcile with Sharpe.)
    annual_alpha = _resolve(annual_alpha, bt.ann_return_arith if bt else None,
                            _FALLBACK["annual_alpha"])
    annual_sharpe = _resolve(annual_sharpe, bt.sharpe if bt else None,
                             _FALLBACK["annual_sharpe"])
    annual_turnover = _resolve(annual_turnover,
                               bt.annual_turnover_round_trips if bt else None,
                               _FALLBACK["annual_turnover"])
    avg_num_positions = _resolve(avg_num_positions, bt.avg_num_positions if bt else None,
                                 _FALLBACK["avg_num_positions"])
    avg_holding_period_days = _resolve(avg_holding_period_days,
                                       bt.avg_holding_period_days if bt else None,
                                       _FALLBACK["avg_holding_period_days"])
    adv_usd = _resolve(adv_usd, bt.representative_adv_usd if bt else None,
                       _FALLBACK["adv_usd"])

    # Capacity is only well-defined for a profitable strategy (Sharpe>0, alpha>0).
    # A momentum backtest CAN be unprofitable over a given window; rather than
    # crash the capacity model, fall back to the generic demo params and say so.
    if annual_sharpe <= 0 or annual_alpha <= 0:
        print("\n" + "!" * 78)
        print("! WARNING: backtested strategy was UNPROFITABLE over this window "
              f"(alpha={annual_alpha:.2%}, Sharpe={annual_sharpe:.2f}).")
        print("! Capacity is undefined for a losing strategy. Falling back to the")
        print("! generic demo params for the capacity analysis. Supply your own")
        print("! --annual-alpha/--annual-sharpe (or a longer --period) for a real run.")
        print("!" * 78)
        annual_alpha = _FALLBACK["annual_alpha"]
        annual_sharpe = _FALLBACK["annual_sharpe"]

    # ----- 2. single-strategy capacity ------------------------------------ #
    curve = build_capacity_curve(
        eta=fitted_eta, alpha=fitted_alpha,
        annual_alpha=annual_alpha, annual_sharpe=annual_sharpe,
        annual_turnover=annual_turnover, avg_num_positions=avg_num_positions,
        avg_holding_period_days=avg_holding_period_days, adv_usd=adv_usd,
        position_weight=position_weight,
        aum_min=aum_min, aum_max=aum_max, n_points=n_points,
    )
    print()
    print_capacity_summary(curve)

    # ----- 3. multi-strategy across correlation scenarios ----------------- #
    specs = default_three_strategies(
        eta=fitted_eta, alpha=fitted_alpha, adv_usd=adv_usd,
        base_alpha=annual_alpha, base_sharpe=annual_sharpe,
    )
    # Absolute IR floor for the correlation-sensitive capacity convention:
    # 50% of the FULLY-CORRELATED (rho=1, no diversification benefit) combined
    # gross IR. Held FIXED across all rho so lower correlation shows higher
    # capacity. At rho=1 the absolute-floor capacity coincides with the relative
    # 50%-IR capacity; at lower rho it exceeds it -- that gap IS the benefit.
    ref = combined_capacity(specs, correlation=1.0,
                            aum_min=aum_min, aum_max=aum_max,
                            n_points=max(n_points, 120))
    ir_floor = 0.5 * ref.combined_ir_zero
    multi_results = [
        combined_capacity(specs, correlation=rho, ir_floor=ir_floor,
                          aum_min=aum_min, aum_max=aum_max, n_points=max(n_points, 120))
        for rho in correlations
    ]
    print()
    print_multi_strategy_summary(multi_results)

    # ----- 4. plots ------------------------------------------------------- #
    plot_paths = {}
    if make_plots:
        if calib is not None:
            plot_paths["calibration_fit"] = plots.plot_calibration_fit(calib, outdir)
        if bt is not None:
            plot_paths["backtest_equity"] = plots.plot_backtest(bt, outdir)
        plot_paths["ir_vs_aum"] = plots.plot_ir_vs_aum(curve, outdir)
        plot_paths["impact_cost_vs_aum"] = plots.plot_impact_cost_vs_aum(curve, outdir)
        plot_paths["liq_sharpe_vs_aum"] = plots.plot_liq_sharpe_vs_aum(curve, outdir)
        plot_paths["multi_strategy"] = plots.plot_multi_strategy(multi_results, outdir)

    # ----- 5. final summary block ----------------------------------------- #
    _print_final_summary(fitted_eta, fitted_alpha, calib, bt, curve, multi_results, plot_paths)

    return {
        "calibration": calib,
        "backtest": bt,
        "eta": fitted_eta,
        "alpha": fitted_alpha,
        "curve": curve,
        "multi": multi_results,
        "plots": plot_paths,
    }


def _print_final_summary(eta, alpha, calib, bt, curve, multi_results, plot_paths):
    print()
    print("#" * 78)
    print("# FINAL SUMMARY")
    print("#" * 78)
    # fitted eta/alpha + proxy caveat
    r2 = f"{calib.r_squared:.3f}" if calib is not None else "n/a (user-supplied)"
    print(f"  Impact model (PROXY): eta={eta:.6f} ({eta*1e4:.1f} bps @ part=1), "
          f"alpha={alpha:.3f}, R²={r2}")
    print("  ^ proxy-calibrated from daily volatility-vs-volume, NOT executed fills.")
    print("-" * 78)
    # backtest performance (gross of impact)
    if bt is not None:
        print("  Backtest (GROSS of impact):")
        print(f"    annualized return : {bt.ann_return:.2%} (geo) / "
              f"{bt.ann_return_arith:.2%} (arith)")
        print(f"    annualized std dev: {bt.ann_volatility:.2%}")
        print(f"    Sharpe ratio      : {bt.sharpe:.2f}   max drawdown: {bt.max_drawdown:.2%}")
        print(f"    -> fed capacity as: alpha={curve.annual_alpha:.2%}, "
              f"Sharpe={curve.annual_sharpe:.2f}, turnover={curve.annual_turnover:.1f} rt/yr,")
        print(f"       #pos={curve.avg_num_positions:.0f}, "
              f"ADV=${curve.adv_usd:,.0f}/name")
        print("-" * 78)
    # capacity + convention caveat
    if np.isnan(curve.capacity_aum):
        print(f"  Capacity (50%-IR convention): > ${curve.aum_grid[-1]:,.0f} (beyond grid)")
    else:
        print(f"  Capacity (50%-IR convention): ${curve.capacity_aum:,.0f}")
    print("  ^ '50%-IR' is a chosen convention; other conventions differ.")
    print("-" * 78)
    # liq-adj Sharpe at illustrative AUM
    print("  Liquidity-adjusted Sharpe at illustrative AUM:")
    for level in (1e7, 1e8, 1e9):
        if level < curve.aum_grid[0] or level > curve.aum_grid[-1]:
            continue
        m = liquidity_adjusted_sharpe_at(curve, level)
        print(f"    ${level:>13,.0f}: Sharpe {m['liq_sharpe']:.3f} "
              f"(gross {curve.ir_zero:.3f}), drag {m['impact_drag_bps']:.1f} bps")
    print("-" * 78)
    # multi-strategy benefit per correlation
    print("  Multi-strategy combined capacity by correlation (benefit = TE reduction,")
    print("  NOT impact reduction):")
    if multi_results:
        print(f"    sum-of-standalone reference: ${multi_results[0].sum_of_standalone:,.0f}")
        print(f"    NOTE: 50%-IR RELATIVE capacity is correlation-invariant (TE cancels);")
        print(f"    the benefit appears only under the ABSOLUTE IR floor "
              f"({multi_results[0].ir_floor:.3f}).")
        for r in multi_results:
            absf = (">grid max" if np.isnan(r.combined_capacity_at_floor)
                    else f"${r.combined_capacity_at_floor:,.0f}")
            ratio = (r.combined_capacity_at_floor / r.sum_of_standalone
                     if not np.isnan(r.combined_capacity_at_floor) and r.sum_of_standalone > 0
                     else float("nan"))
            ratio_str = f"{ratio:.2f}x sum" if not np.isnan(ratio) else "n/a"
            print(f"    ρ={r.correlation:.2f}: abs-floor capacity {absf} ({ratio_str}), "
                  f"combined TE {r.combined_tracking_error_frac:.3%}")
    if plot_paths:
        print("-" * 78)
        print("  Plots saved:")
        for k, p in plot_paths.items():
            print(f"    {k:<20}: {p}")
    print("#" * 78)


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Strategy-AUM capacity & liquidity-adjusted Sharpe toolkit "
                    "(proxy-calibrated impact).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS),
                   help="Calibration universe (swap for the strategy's real instruments).")
    p.add_argument("--period", default="2y", help="yfinance lookback period.")
    p.add_argument("--impact-proxy", choices=["range", "return"], default="range",
                   help="Daily impact proxy: (High-Low)/Close or |daily return|.")
    p.add_argument("--adv-window", type=int, default=20,
                   help="Trailing window (days) for avg-volume in participation proxy.")

    # Strategy params default to None => MEASURED by the backtest. Pass a number
    # to override a single param with your own measured value.
    p.add_argument("--annual-alpha", type=float, default=None,
                   help="Gross annual alpha (decimal). Default: from backtest.")
    p.add_argument("--annual-sharpe", type=float, default=None,
                   help="Gross annual Sharpe. Default: from backtest.")
    p.add_argument("--annual-turnover", type=float, default=None,
                   help="Turnover in ROUND TRIPS per year. Default: from backtest.")
    p.add_argument("--num-positions", type=float, default=None,
                   help="Average number of concurrent positions. Default: from backtest.")
    p.add_argument("--holding-days", type=float, default=None,
                   help="Average holding period (trading days). Default: from backtest.")
    p.add_argument("--adv-usd", type=float, default=None,
                   help="Representative daily DOLLAR volume per name (USD). Default: from backtest.")
    p.add_argument("--position-weight", type=float, default=1.0,
                   help="Fraction of AUM per position slot (see trade_size_Q).")

    # backtest controls
    p.add_argument("--no-backtest", action="store_true",
                   help="Skip the backtest; use generic/override strategy params.")
    p.add_argument("--bt-lookback", type=int, default=252,
                   help="Momentum signal lookback (trading days).")
    p.add_argument("--bt-skip", type=int, default=21,
                   help="Days skipped at recent end of signal window (trading days).")
    p.add_argument("--bt-rebalance-days", type=int, default=21,
                   help="Rebalance frequency (trading days).")
    p.add_argument("--bt-quantile", type=float, default=0.2,
                   help="Fraction of names in each long/short leg.")
    p.add_argument("--long-short", dest="long_only", action="store_false",
                   help="Revert to the (defective) dollar-neutral long-SHORT book. "
                        "Default is the FIXED long-only book (short leg removed).")
    p.set_defaults(long_only=True)
    p.add_argument("--risk-free-rate", type=float, default=0.0,
                   help="Annual risk-free rate (decimal) for the Sharpe numerator.")

    p.add_argument("--aum-min", type=float, default=1e6, help="AUM grid lower bound (USD).")
    p.add_argument("--aum-max", type=float, default=1e10, help="AUM grid upper bound (USD).")
    p.add_argument("--n-points", type=int, default=80, help="Log-spaced AUM grid points.")
    p.add_argument("--correlations", nargs="+", type=float, default=[0.1, 0.4, 0.7],
                   help="Inter-strategy correlation scenarios for the combined book.")

    p.add_argument("--eta", type=float, default=None,
                   help="Override / supply impact eta (skip or augment calibration).")
    p.add_argument("--alpha", type=float, default=None,
                   help="Override / supply impact alpha exponent.")
    p.add_argument("--skip-calibration", action="store_true",
                   help="Skip yfinance download; requires --eta and --alpha.")
    p.add_argument("--outdir", default="outputs", help="Directory for saved plots.")
    p.add_argument("--no-plots", action="store_true", help="Disable plot generation.")
    return p


def main(argv=None):
    args = _build_argparser().parse_args(argv)
    run_full_analysis(
        tickers=args.tickers, period=args.period, impact_proxy=args.impact_proxy,
        adv_window=args.adv_window,
        annual_alpha=args.annual_alpha, annual_sharpe=args.annual_sharpe,
        annual_turnover=args.annual_turnover, avg_num_positions=args.num_positions,
        avg_holding_period_days=args.holding_days, adv_usd=args.adv_usd,
        position_weight=args.position_weight,
        run_bt=not args.no_backtest, bt_lookback=args.bt_lookback, bt_skip=args.bt_skip,
        bt_rebalance_days=args.bt_rebalance_days, bt_quantile=args.bt_quantile,
        long_only=args.long_only, risk_free_rate=args.risk_free_rate,

        aum_min=args.aum_min, aum_max=args.aum_max, n_points=args.n_points,
        correlations=tuple(args.correlations),
        eta=args.eta, alpha=args.alpha, skip_calibration=args.skip_calibration,
        outdir=args.outdir, make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()
