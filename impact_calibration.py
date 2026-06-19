"""
impact_calibration.py
======================

Estimate a power-law market-impact model

        impact ~= eta * (participation_ratio) ** alpha

from PUBLIC DAILY OHLCV data (via yfinance).

------------------------------------------------------------------------------
READ THIS BEFORE USING ANY NUMBER THIS MODULE PRODUCES
------------------------------------------------------------------------------
This is a CALIBRATION FROM A PROXY, not a calibration from real trade fills.

yfinance only exposes daily Open/High/Low/Close/Volume. It does NOT expose
order-level fills, so we cannot observe "price change caused by our trades."
Instead we build two *proxies* from daily data:

  * impact proxy        : a normalized intraday price-range or |daily return|,
                          used as a stand-in for "price impact realized today".
  * trade-size proxy    : today's volume divided by the trailing 20-day average
                          volume (a participation-rate-like ratio), used as a
                          stand-in for "trade size / ADV".

We then fit, in log-log space,

        log(impact_proxy) = log(eta) + alpha * log(volume_ratio)

and report eta = exp(intercept), alpha = slope, plus the regression R^2.

The fitted eta/alpha therefore describe how *daily volatility co-moves with
daily volume turnover across this specific ticker universe*. They are a
DEFENSIBLE BUT INDIRECT proxy for execution impact. They are NOT measured from
this strategy's fills, and they are only meaningful to the extent that the
calibration universe resembles the instruments the strategy actually trades.

Swap the `tickers=` argument for the strategy's real traded universe to make
the calibration relevant to that strategy.
------------------------------------------------------------------------------
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Sequence

import numpy as np
import pandas as pd


# A default universe of 50 liquid, large-cap S&P 500 names. This is ONLY a demo
# default; pass `tickers=[...]` to calibrate on the strategy's real universe.
DEFAULT_TICKERS: tuple[str, ...] = (
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "BRK-B", "JPM", "V",
    "UNH", "XOM", "JNJ", "WMT", "MA", "PG", "HD", "CVX", "LLY", "ABBV",
    "MRK", "AVGO", "PEP", "KO", "COST", "BAC", "TMO", "MCD", "CSCO", "ADBE",
    "ACN", "ABT", "CRM", "DHR", "LIN", "NKE", "DIS", "VZ", "TXN", "NEE",
    "PM", "WFC", "BMY", "RTX", "UPS", "AMD", "QCOM", "HON", "ORCL", "INTC",
)

# How many trailing days define "average volume" for the participation proxy.
DEFAULT_ADV_WINDOW = 20

# The proxy caveat, kept as a single reusable string so every downstream report
# can reach it in the same output. Never present eta/alpha without printing this.
PROXY_CAVEAT = (
    "WARNING - PROXY CALIBRATION, NOT REAL FILLS:\n"
    "  eta/alpha were fit from a VOLATILITY-vs-VOLUME proxy on public daily\n"
    "  OHLCV data for a specific ticker universe. The 'impact' is a normalized\n"
    "  daily price range/return; the 'trade size' is daily volume / trailing\n"
    "  average volume. This is NOT a calibration against this strategy's actual\n"
    "  executed fills, and is only meaningful if the calibration universe\n"
    "  resembles the strategy's traded instruments. Treat eta/alpha as\n"
    "  order-of-magnitude proxies, not measured execution costs."
)


@dataclasses.dataclass
class CalibrationResult:
    """Outcome of the log-log impact regression.

    Attributes
    ----------
    eta : float
        Power-law scale. With the units used here (see notes), `eta` is the
        modeled impact proxy at participation_ratio == 1.0 (i.e. trading one
        day's worth of average volume). DIMENSIONLESS fraction of price
        (e.g. 0.02 == 2% == 200 bps) because the impact proxy is a fractional
        price range / return.
    alpha : float
        Power-law exponent (slope in log-log space). Classic square-root-impact
        theory expects alpha ~ 0.5; this proxy will report whatever the data
        gives. DIMENSIONLESS.
    r_squared : float
        Goodness of fit of the log-log OLS. DIMENSIONLESS in [0, 1].
    n_obs : int
        Number of pooled ticker-day observations used in the fit.
    intercept : float
        Raw OLS intercept = log(eta).
    impact_proxy : str
        Which impact proxy was used ('range' or 'return').
    adv_window : int
        Trailing window (days) used for the average-volume denominator.
    tickers : tuple[str, ...]
        The calibration universe actually used (after dropping any that failed
        to download).
    log_x : np.ndarray
        log(volume_ratio) for every pooled observation (for plotting).
    log_y : np.ndarray
        log(impact_proxy) for every pooled observation (for plotting).
    per_ticker : pd.DataFrame
        Per-ticker (eta, alpha, r_squared, n_obs) for distribution inspection.
    """

    eta: float
    alpha: float
    r_squared: float
    n_obs: int
    intercept: float
    impact_proxy: str
    adv_window: int
    tickers: tuple[str, ...]
    log_x: np.ndarray
    log_y: np.ndarray
    per_ticker: pd.DataFrame

    def predict(self, participation_ratio: np.ndarray | float) -> np.ndarray | float:
        """Modeled impact (fraction of price) at a given participation ratio.

        participation_ratio is Q/ADV (trade size / average daily volume),
        DIMENSIONLESS. Returns the impact as a fraction of price
        (multiply by 1e4 for bps).
        """
        return self.eta * np.power(participation_ratio, self.alpha)


def _download_ohlcv(
    tickers: Sequence[str],
    period: str,
    interval: str,
) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV per ticker via yfinance.

    Returns a dict {ticker: DataFrame[Open,High,Low,Close,Volume]}. Tickers that
    fail to download or come back empty are silently skipped (and reported by
    the caller via the surviving ticker list).
    """
    import yfinance as yf

    raw = yf.download(
        list(tickers),
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    out: dict[str, pd.DataFrame] = {}
    # yfinance returns a column MultiIndex (ticker, field) for multi-ticker
    # requests and a flat frame for a single ticker. Normalize both.
    if isinstance(raw.columns, pd.MultiIndex):
        for t in tickers:
            if t in raw.columns.get_level_values(0):
                df = raw[t].dropna(how="all")
                if not df.empty:
                    out[t] = df
    else:
        df = raw.dropna(how="all")
        if not df.empty:
            out[tickers[0]] = df
    return out


def download_ohlcv(
    tickers: Sequence[str],
    *,
    period: str = "2y",
    interval: str = "1d",
) -> dict[str, pd.DataFrame]:
    """Public wrapper around the yfinance download.

    Returns {ticker: DataFrame[Open,High,Low,Close,Volume]}. Exposed so the
    backtest and the calibration can SHARE a single download instead of hitting
    yfinance twice.
    """
    return _download_ohlcv(tickers, period=period, interval=interval)


def _ticker_day_proxies(
    df: pd.DataFrame,
    impact_proxy: str,
    adv_window: int,
) -> pd.DataFrame:
    """Build (volume_ratio, impact) per day for one ticker.

    volume_ratio = Volume / trailing `adv_window`-day average Volume.
        DIMENSIONLESS participation-rate-like ratio (proxy for trade size/ADV).
    impact:
        'range'  -> (High - Low) / Close       (fractional intraday range)
        'return' -> |Close.pct_change()|        (absolute fractional daily return)
        Both are DIMENSIONLESS fractions of price.

    Rows with non-positive or NaN values in either column are dropped so the
    subsequent log-log regression is well defined.
    """
    out = pd.DataFrame(index=df.index)

    avg_vol = df["Volume"].rolling(adv_window, min_periods=adv_window).mean()
    out["volume_ratio"] = df["Volume"] / avg_vol

    if impact_proxy == "range":
        out["impact"] = (df["High"] - df["Low"]) / df["Close"]
    elif impact_proxy == "return":
        out["impact"] = df["Close"].pct_change().abs()
    else:
        raise ValueError(f"impact_proxy must be 'range' or 'return', got {impact_proxy!r}")

    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out[(out["volume_ratio"] > 0) & (out["impact"] > 0)]
    return out


def _loglog_ols(volume_ratio: np.ndarray, impact: np.ndarray) -> tuple[float, float, float]:
    """OLS of log(impact) on log(volume_ratio).

    Returns (intercept, slope, r_squared). intercept = log(eta), slope = alpha.
    """
    x = np.log(volume_ratio)
    y = np.log(impact)
    # Design matrix [1, x]; np.polyfit(deg=1) gives [slope, intercept].
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(intercept), float(slope), r_squared


def calibrate_impact(
    tickers: Sequence[str] = DEFAULT_TICKERS,
    *,
    period: str = "2y",
    interval: str = "1d",
    impact_proxy: str = "range",
    adv_window: int = DEFAULT_ADV_WINDOW,
    print_caveat: bool = True,
    data: dict[str, pd.DataFrame] | None = None,
) -> CalibrationResult:
    """Calibrate eta/alpha from a daily-OHLCV impact proxy.

    Parameters
    ----------
    tickers : sequence of str
        Calibration universe. Default is 50 liquid S&P 500 names. SWAP THIS for
        the strategy's real traded instruments to make the fit relevant.
    period : str
        yfinance lookback (e.g. '2y'). ~2 years of daily data by default.
    interval : str
        yfinance bar size. Daily ('1d') only; this proxy is a daily model.
    impact_proxy : {'range', 'return'}
        'range'  uses (High-Low)/Close as the daily impact proxy (default;
                 captures realized intraday volatility regardless of direction).
        'return' uses |daily return| instead.
    adv_window : int
        Trailing window (trading days) for the average-volume denominator of the
        participation ratio. Default 20.
    print_caveat : bool
        If True, print the PROXY_CAVEAT and a fit summary to stdout. The caveat
        is intentionally hard to bypass: anything that prints eta/alpha should
        also surface this.

    Returns
    -------
    CalibrationResult

    Notes on units
    --------------
    * volume_ratio (x) is DIMENSIONLESS (Q/ADV proxy).
    * impact proxy (y) is a DIMENSIONLESS fraction of price.
    * Hence eta is a fraction of price at participation==1, and alpha is a pure
      exponent. Convert eta or predicted impact to bps by multiplying by 1e4.

    Pooling choice
    --------------
    We fit ONE pooled regression across all ticker-days (reported as the headline
    eta/alpha) AND a per-ticker regression (returned in `per_ticker`) so the
    cross-sectional distribution of the fit can be inspected. The headline number
    is the pooled fit.
    """
    # Reuse caller-supplied data if given (avoids a duplicate yfinance hit when
    # the backtest already downloaded the same universe).
    if data is None:
        data = _download_ohlcv(tickers, period=period, interval=interval)
    if not data:
        raise RuntimeError(
            "No OHLCV data downloaded for any requested ticker. Check connectivity "
            "or the ticker symbols."
        )

    frames = []
    per_ticker_rows = []
    for t, df in data.items():
        proxies = _ticker_day_proxies(df, impact_proxy=impact_proxy, adv_window=adv_window)
        if len(proxies) < adv_window:  # too little data to be meaningful
            continue
        proxies = proxies.assign(ticker=t)
        frames.append(proxies)

        # per-ticker fit for distribution reporting
        try:
            b0, b1, r2 = _loglog_ols(
                proxies["volume_ratio"].to_numpy(), proxies["impact"].to_numpy()
            )
            per_ticker_rows.append(
                {"ticker": t, "eta": float(np.exp(b0)), "alpha": b1,
                 "r_squared": r2, "n_obs": len(proxies)}
            )
        except Exception:  # degenerate ticker; skip from the distribution table
            pass

    if not frames:
        raise RuntimeError("No ticker produced enough valid observations to fit.")

    pooled = pd.concat(frames, ignore_index=True)
    intercept, slope, r2 = _loglog_ols(
        pooled["volume_ratio"].to_numpy(), pooled["impact"].to_numpy()
    )
    eta = float(np.exp(intercept))

    per_ticker = pd.DataFrame(per_ticker_rows).sort_values("ticker").reset_index(drop=True)
    surviving = tuple(sorted({t for t in pooled["ticker"].unique()}))

    result = CalibrationResult(
        eta=eta,
        alpha=slope,
        r_squared=r2,
        n_obs=len(pooled),
        intercept=intercept,
        impact_proxy=impact_proxy,
        adv_window=adv_window,
        tickers=surviving,
        log_x=np.log(pooled["volume_ratio"].to_numpy()),
        log_y=np.log(pooled["impact"].to_numpy()),
        per_ticker=per_ticker,
    )

    if print_caveat:
        print_calibration_summary(result)

    return result


def print_calibration_summary(result: CalibrationResult) -> None:
    """Print eta/alpha, fit quality, the per-ticker spread, and the proxy caveat.

    The caveat is printed alongside the numbers so eta/alpha never appear without
    the reader being told what they actually represent.
    """
    print("=" * 78)
    print("IMPACT CALIBRATION (proxy)")
    print("=" * 78)
    print(f"  universe size      : {len(result.tickers)} tickers")
    print(f"  impact proxy       : {result.impact_proxy} "
          f"({'(High-Low)/Close' if result.impact_proxy == 'range' else '|daily return|'})")
    print(f"  ADV window         : {result.adv_window} trading days")
    print(f"  pooled observations: {result.n_obs:,} ticker-days")
    print("-" * 78)
    print(f"  eta   (impact @ participation=1) : {result.eta:.6f}  "
          f"= {result.eta * 1e4:,.1f} bps of price")
    print(f"  alpha (power-law exponent)       : {result.alpha:.4f}  "
          f"(sqrt-impact theory ~ 0.5)")
    print(f"  R^2   (log-log fit)              : {result.r_squared:.4f}")
    if not result.per_ticker.empty:
        pt = result.per_ticker
        print("-" * 78)
        print("  per-ticker fit distribution (cross-sectional spread):")
        print(f"    eta   median {pt['eta'].median():.6f}  "
              f"[p10 {pt['eta'].quantile(.1):.6f}, p90 {pt['eta'].quantile(.9):.6f}]")
        print(f"    alpha median {pt['alpha'].median():.4f}  "
              f"[p10 {pt['alpha'].quantile(.1):.4f}, p90 {pt['alpha'].quantile(.9):.4f}]")
        print(f"    R^2   median {pt['r_squared'].median():.4f}")
    print("-" * 78)
    for line in PROXY_CAVEAT.splitlines():
        print("  " + line)
    print("=" * 78)


if __name__ == "__main__":
    # Quick standalone calibration on the default universe.
    res = calibrate_impact()
    print(f"\nDone. eta={res.eta:.6f}, alpha={res.alpha:.4f}, R^2={res.r_squared:.4f}")
