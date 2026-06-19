"""
backtest.py
===========

A self-contained, GROSS-OF-IMPACT backtest of a cross-sectional momentum
strategy on the calibration universe. Its job is to PRODUCE the strategy's
performance statistics (annualized return, annualized standard deviation, Sharpe)
and the structural parameters the capacity model needs (turnover in round
trips/year, average number of positions, average holding period, representative
ADV), so those numbers are MEASURED from a backtest rather than assumed.

------------------------------------------------------------------------------
WHAT "GROSS OF IMPACT" MEANS HERE (important for how this feeds capacity_model)
------------------------------------------------------------------------------
This backtest applies NO market-impact cost and NO commissions. Its Sharpe and
return are the zero-impact ("paper") figures. That is exactly the input
capacity_model.build_capacity_curve expects for `annual_alpha` / `annual_sharpe`:
the capacity model then subtracts the proxy-calibrated impact drag as AUM grows.
So: backtest = the AUM->0 corner; capacity model = how it decays with AUM.

The strategy is a standard dollar-neutral cross-sectional momentum book:
  * signal  : trailing return over [t-lookback, t-skip] (classic 12-1 momentum
              when lookback=252, skip=21), measured per name.
  * holdings: long the top `quantile` fraction, short the bottom `quantile`,
              equal weight within each leg, GROSS exposure = 1.0 (each leg 0.5),
              NET exposure = 0 (dollar neutral).
  * rebalance every `rebalance_days`; weights held fixed between rebalances.
This is a demonstrator on liquid names; swap the universe / signal for the real
strategy. Everything is parameterized.
------------------------------------------------------------------------------
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd

from impact_calibration import DEFAULT_TICKERS, download_ohlcv

TRADING_DAYS = 252  # trading days per year (annualization factor)


@dataclasses.dataclass
class BacktestResult:
    """Performance + structural stats from the backtest.

    Return-like fields are decimals (0.08 == 8%). Statistics are GROSS of impact.
    """

    # --- headline performance (what the user asked for) ---
    ann_return: float          # annualized return, decimal/yr (geometric)
    ann_return_arith: float    # annualized return, decimal/yr (arithmetic mean*252)
    ann_volatility: float      # annualized standard deviation of returns, decimal/yr
    sharpe: float              # (ann_return_arith - rf) / ann_volatility
    risk_free_rate: float      # annual rf used, decimal
    max_drawdown: float        # worst peak-to-trough on the equity curve, decimal (<=0)

    # --- structural params consumed by capacity_model ---
    annual_turnover_round_trips: float  # round trips / year (capacity convention)
    avg_num_positions: float            # avg count of nonzero holdings
    avg_holding_period_days: float      # ~ TRADING_DAYS / round-trips (trading days)
    representative_adv_usd: float       # median per-name daily $ volume, USD

    # --- diagnostics / plotting ---
    n_days: int
    n_rebalances: int
    daily_returns: pd.Series            # gross daily strategy returns
    equity_curve: pd.Series             # cumulative (1+r).cumprod()
    tickers: tuple[str, ...]
    # echo of strategy config
    lookback: int
    skip: int
    rebalance_days: int
    quantile: float
    long_only: bool = False
    trades: "pd.DataFrame | None" = None  # per-name per-holding-period trade ledger


def _close_volume_frames(
    data: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble aligned Close and dollar-Volume panels (date x ticker)."""
    closes, dollar_vol = {}, {}
    for t, df in data.items():
        if "Close" not in df or "Volume" not in df:
            continue
        closes[t] = df["Close"]
        dollar_vol[t] = df["Close"] * df["Volume"]  # $ volume per day
    close = pd.DataFrame(closes).sort_index()
    dvol = pd.DataFrame(dollar_vol).sort_index()
    return close, dvol


def _build_trade_ledger(
    close: pd.DataFrame,
    rets: pd.DataFrame,
    rebalance_events: list[tuple[int, pd.Series, pd.Series]],
    n_obs: int,
) -> pd.DataFrame:
    """One row per (name, holding period) position = one 'trade'.

    A trade opened at rebalance iloc `i` with weight `w` earns returns on days
    i+1 .. j (j = next rebalance iloc), matching the portfolio's
    weights.shift(1)*rets accounting exactly. So:

        asset_holding_ret = sum of daily returns of the name over (i, j]
        pnl               = w * asset_holding_ret   (contribution to book return)

    Columns: rebalance_date, exit_date, name, direction, weight, signal,
    holding_days, asset_holding_ret, pnl.
    """
    rows = []
    for k, (i, w, signal) in enumerate(rebalance_events):
        j = rebalance_events[k + 1][0] if k + 1 < len(rebalance_events) else n_obs - 1
        if j <= i:
            continue
        window = rets.iloc[i + 1:j + 1]  # returns realized while this book is held
        held = w[w != 0.0]
        for name, wt in held.items():
            if name not in window.columns:
                continue
            asset_ret = float(window[name].sum())
            rows.append({
                "rebalance_date": close.index[i],
                "exit_date": close.index[min(j, n_obs - 1)],
                "name": name,
                "direction": "long" if wt > 0 else "short",
                "weight": float(wt),
                "signal": float(signal.get(name, np.nan)),
                "holding_days": int(j - i),
                "asset_holding_ret": asset_ret,
                "pnl": float(wt) * asset_ret,
            })
    return pd.DataFrame(rows)


def run_backtest(
    tickers=DEFAULT_TICKERS,
    *,
    period: str = "2y",
    data: dict[str, pd.DataFrame] | None = None,
    lookback: int = 252,
    skip: int = 21,
    rebalance_days: int = 21,
    quantile: float = 0.2,
    long_only: bool = False,
    risk_free_rate: float = 0.0,
    print_summary: bool = True,
) -> BacktestResult:
    """Run the cross-sectional momentum backtest and compute statistics.

    Parameters (units explicit)
    ---------------------------
    tickers : sequence of str
        Trading universe. Default = the 50-name calibration universe.
    period : str
        yfinance lookback if `data` not supplied.
    data : dict or None
        Preloaded {ticker: OHLCV} (share the calibration download). If None,
        downloads here.
    lookback : int
        Momentum signal lookback in TRADING DAYS (252 ~ 12 months).
    skip : int
        Days skipped at the recent end of the signal window in TRADING DAYS
        (21 ~ 1 month) -- the classic 12-1 momentum gap to avoid short-term
        reversal.
    rebalance_days : int
        Rebalance frequency in TRADING DAYS.
    quantile : float
        Fraction of names in each leg (0.2 = top 20% long, bottom 20% short).
    risk_free_rate : float
        Annual risk-free rate (decimal) for the Sharpe numerator. Default 0.
    print_summary : bool
        Print the stats block to stdout.

    Returns
    -------
    BacktestResult

    Sharpe / annualization conventions (stated, not assumed)
    --------------------------------------------------------
    * daily strategy return r_t = sum_i w_i(t) * simple_return_i(t), weights from
      the most recent rebalance (held fixed in between), dollar-neutral, gross=1.
    * ann_volatility   = std(r_t, ddof=1) * sqrt(252).
    * ann_return_arith = mean(r_t) * 252.
    * ann_return (geom)= prod(1+r_t)^(252/N) - 1.
    * sharpe           = (ann_return_arith - risk_free_rate) / ann_volatility.
      (Arithmetic numerator is the standard Sharpe convention; geometric return
      is reported alongside for honesty about compounding.)
    """
    if data is None:
        data = download_ohlcv(tickers, period=period)
    if not data:
        raise RuntimeError("No OHLCV data for the backtest universe.")

    close, dvol = _close_volume_frames(data)
    rets = close.pct_change()  # simple daily returns, date x ticker

    n_obs = len(close)
    if n_obs <= lookback + skip + rebalance_days:
        warnings.warn(
            f"Only {n_obs} days of data but lookback+skip={lookback + skip}; "
            "the backtest window will be very short. Increase --period or reduce "
            "--lookback for a meaningful result.",
            stacklevel=2,
        )

    # Build target weights on rebalance dates, then forward-fill (hold between).
    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    rebalance_idx = list(range(lookback + skip, n_obs, rebalance_days))
    n_rebalances = 0
    rebalance_events: list[tuple[int, pd.Series, pd.Series]] = []  # (iloc, w, signal)

    for i in rebalance_idx:
        # signal = return over [i-lookback, i-skip] (skip most recent `skip` days)
        past = close.iloc[i - lookback]
        recent = close.iloc[i - skip]
        signal = (recent / past - 1.0)
        signal = signal.dropna()
        if len(signal) < 5:  # not enough names to rank
            continue
        k = max(1, int(np.floor(len(signal) * quantile)))
        ranked = signal.sort_values()
        shorts = ranked.index[:k]
        longs = ranked.index[-k:]

        w = pd.Series(0.0, index=close.columns)
        if long_only:
            # Long-only: fully invested in the top-momentum quantile, gross 1.0,
            # NO short leg. (The diagnosis found the short leg has negative
            # expectancy and a fat left tail in this drifting universe.)
            w[longs] = 1.0 / len(longs)
        else:
            # Dollar-neutral: gross 1.0 split 0.5 long / 0.5 short.
            w[longs] = 0.5 / len(longs)
            w[shorts] = -0.5 / len(shorts)
        # hold from this rebalance until the next one
        weights.iloc[i:] = 0.0
        weights.iloc[i:] = w.values
        n_rebalances += 1
        rebalance_events.append((i, w.copy(), signal.copy()))

    # Daily strategy return: yesterday's weights applied to today's returns
    # (weights are decided at close of the rebalance day; returns realized next).
    strat_ret = (weights.shift(1) * rets).sum(axis=1)
    # restrict to the live backtest window
    start = lookback + skip
    strat_ret = strat_ret.iloc[start:].dropna()

    if strat_ret.empty or strat_ret.std() == 0:
        raise RuntimeError(
            "Backtest produced no usable returns (insufficient history). "
            "Increase --period or reduce --lookback."
        )

    # ---- performance statistics ----
    n_days = len(strat_ret)
    mean_d = float(strat_ret.mean())
    std_d = float(strat_ret.std(ddof=1))
    ann_vol = std_d * np.sqrt(TRADING_DAYS)
    ann_ret_arith = mean_d * TRADING_DAYS
    equity = (1.0 + strat_ret).cumprod()
    ann_ret_geom = float(equity.iloc[-1] ** (TRADING_DAYS / n_days) - 1.0)
    sharpe = (ann_ret_arith - risk_free_rate) / ann_vol if ann_vol > 0 else float("nan")

    running_max = equity.cummax()
    max_dd = float((equity / running_max - 1.0).min())

    # ---- structural parameters for capacity_model ----
    # one-way turnover per rebalance = 0.5 * sum|Δw|; annual round trips/year =
    # annualized one-way (buy-side) turnover. See capacity_model convention:
    # holding the whole book for H days => ~252/H round trips/yr.
    dw = weights.diff().abs().sum(axis=1)               # sum|Δw| per day
    one_way_per_event = 0.5 * dw[dw > 0]                # nonzero only on rebalances
    avg_one_way = float(one_way_per_event.mean()) if len(one_way_per_event) else 0.0
    rebalances_per_year = TRADING_DAYS / rebalance_days
    annual_round_trips = avg_one_way * rebalances_per_year

    active = (weights != 0).sum(axis=1)
    avg_num_positions = float(active.iloc[start:].mean())

    avg_holding_days = (TRADING_DAYS / annual_round_trips
                        if annual_round_trips > 0 else float("nan"))

    # representative ADV: median over names of each name's mean daily $ volume.
    per_name_adv = dvol.mean(axis=0)
    representative_adv = float(per_name_adv.median())

    # per-trade ledger (one row per name per holding period)
    trades = _build_trade_ledger(close, rets, rebalance_events, n_obs)

    result = BacktestResult(
        ann_return=ann_ret_geom,
        ann_return_arith=ann_ret_arith,
        ann_volatility=ann_vol,
        sharpe=sharpe,
        risk_free_rate=risk_free_rate,
        max_drawdown=max_dd,
        annual_turnover_round_trips=annual_round_trips,
        avg_num_positions=avg_num_positions,
        avg_holding_period_days=avg_holding_days,
        representative_adv_usd=representative_adv,
        n_days=n_days,
        n_rebalances=n_rebalances,
        daily_returns=strat_ret,
        equity_curve=equity,
        tickers=tuple(close.columns),
        lookback=lookback,
        skip=skip,
        rebalance_days=rebalance_days,
        quantile=quantile,
        long_only=long_only,
        trades=trades,
    )

    if print_summary:
        print_backtest_summary(result)
    return result


def print_backtest_summary(r: BacktestResult) -> None:
    """Print the backtest performance + structural stats."""
    mode = "LONG-ONLY (fixed)" if r.long_only else "long-short dollar-neutral"
    print("=" * 78)
    print(f"STRATEGY BACKTEST  (cross-sectional momentum, {mode}, GROSS of impact)")
    print("=" * 78)
    print(f"  universe            : {len(r.tickers)} names")
    print(f"  signal              : {r.lookback}-day momentum, skip {r.skip}d "
          f"(~{r.lookback // 21}-{r.skip // 21} momentum)")
    if r.long_only:
        print(f"  construction        : long-only top {r.quantile:.0%} momentum, "
              f"fully invested, gross 1.0 (short leg removed)")
    else:
        print(f"  construction        : dollar-neutral, top/bottom {r.quantile:.0%} "
              f"each leg, gross 1.0")
    print(f"  rebalance           : every {r.rebalance_days} trading days "
          f"({r.n_rebalances} rebalances)")
    print(f"  backtest length     : {r.n_days} trading days "
          f"(~{r.n_days / TRADING_DAYS:.1f} yr)")
    print("-" * 78)
    print("  PERFORMANCE (gross of impact / costs):")
    print(f"    Annualized return (geometric)  : {r.ann_return:>8.2%}")
    print(f"    Annualized return (arithmetic) : {r.ann_return_arith:>8.2%}")
    print(f"    Annualized std dev (volatility): {r.ann_volatility:>8.2%}")
    print(f"    Sharpe ratio (rf={r.risk_free_rate:.1%})        : {r.sharpe:>8.2f}")
    print(f"    Max drawdown                   : {r.max_drawdown:>8.2%}")
    print("-" * 78)
    print("  STRUCTURAL PARAMS (fed into the capacity model):")
    print(f"    Annual turnover     : {r.annual_turnover_round_trips:.2f} round trips/yr")
    print(f"    Avg # positions     : {r.avg_num_positions:.1f}")
    print(f"    Avg holding period  : {r.avg_holding_period_days:.1f} trading days")
    print(f"    Representative ADV  : ${r.representative_adv_usd:,.0f} / name / day")
    print("-" * 78)
    print("  NOTE: these are ZERO-IMPACT ('paper') statistics -- no market impact")
    print("  or commissions applied. They are the AUM->0 corner; the capacity")
    print("  model then subtracts proxy-calibrated impact drag as AUM grows.")
    print("=" * 78)


if __name__ == "__main__":
    run_backtest()
