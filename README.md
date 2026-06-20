# Strategy Capacity & Liquidity-Adjusted Sharpe Toolkit

Models how strategy AUM degrades performance through market impact, estimates
capacity, and derives a liquidity-adjusted Sharpe ratio. Built for a real
systematic strategy: **cost-accounting correctness is prioritized over visual
polish, and every assumption is an explicit, documented parameter — not a
hardcoded constant.**

## What this does, in plain words

Imagine a trading strategy that works great with a small amount of money. The
question this toolkit answers is: **how much money can you actually run before
your own trading ruins the returns?**

When you trade bigger, your own orders push the price against you (you buy and
the price ticks up, you sell and it ticks down). That cost — "market impact" —
grows with size, so a strategy that looks brilliant on $10M might be mediocre on
$1B and unprofitable on $10B.

The toolkit does four things:

1. **Estimates how much trading moves prices.** It downloads daily stock data
   and measures how much prices swing on busier-than-usual trading days, using
   that as a stand-in for trading cost. *(This is a rough public-data proxy, not
   your real trade costs — the code says so loudly and often.)*
2. **Runs a sample trading strategy** (buy recent winners — "momentum") and
   reports how it did: annual return, Sharpe ratio (return per unit of risk),
   and volatility.
3. **Shows how performance decays as the money grows.** For account sizes from
   $1M to $10B it subtracts the trading-cost drag and plots how the Sharpe falls,
   then estimates the **capacity** — the size where the strategy is only half as
   good as it was when tiny.
4. **Checks whether running several strategies together helps.** It does — but
   only because mixing strategies smooths the ups and downs, *not* because it
   makes trading any cheaper. The code is careful to model this honestly.

Bonus: it also includes a tool that examines individual trades to find what's
broken. That tool revealed the original strategy's "short" bets were losing
money, and fixing it nearly doubled the Sharpe (see results below).

## Headline results (50 liquid S&P 500 names, 5-year window)

The included cross-sectional momentum strategy is backtested gross of impact,
then run through the capacity model. A trade-level audit (100 best / 100 worst
trades) found the short leg was destroying risk-adjusted return; removing it
(long-only, now the default) nearly doubled the Sharpe:

| Strategy | Annualized return | Std dev (ann.) | Sharpe | Max drawdown |
|---|---|---|---|---|
| Long-short (original, defective) | 8.34% | 12.24% | 0.72 | −17.8% |
| **Long-only (fixed, default)** | **37.28%** | **21.45%** | **1.58** | −22.6% |

Returns are geometric and **gross of market impact** ("paper"); the capacity
model then subtracts proxy-calibrated impact drag as AUM grows. Long-only
mega-cap momentum carries market beta, so part of the 37% reflects the
bull-market window — see the [diagnosis & fix](#diagnosis--fix-found-via-analyze_tradespy)
for the full caveat. Reproduce with `python run_analysis.py --period 5y`.

## ⚠️ Read this first: it is calibrated from a PROXY, not real fills

yfinance only provides daily OHLCV, not order-level fills. So the impact
parameters `eta` and `alpha` are **not** measured from "price changes caused by
our trades." They are fit from a public-data proxy:

- **impact proxy** per ticker-day: `(High − Low) / Close` (or `|daily return|`)
- **trade-size proxy**: `Volume / trailing-20d-avg Volume` (participation-like)
- fit `log(impact) = log(eta) + alpha·log(volume_ratio)` by OLS.

The reported `eta`/`alpha` describe how daily volatility co-moves with daily
volume turnover across the **calibration universe**. They are a defensible but
indirect proxy for execution impact, only meaningful if that universe resembles
the instruments the strategy actually trades. The proxy warning prints in the
same output as every number derived from it. Swap `--tickers` for the real
universe to make the calibration relevant.

## Install & run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# default: backtest 50 liquid S&P 500 names, measure return/std/Sharpe,
# then feed capacity. Use 5y so the 12-1 momentum signal has history:
python run_analysis.py --period 5y

# a REAL strategy — drop in its own universe and measured params:
python run_analysis.py \
    --tickers AAPL MSFT NVDA AMZN GOOGL \
    --annual-alpha 0.12 --annual-sharpe 1.6 \
    --annual-turnover 25 --num-positions 40 --holding-days 10 \
    --adv-usd 3e8 --correlations 0.1 0.4 0.7

# offline / no network — supply eta & alpha directly:
python run_analysis.py --eta 0.02 --alpha 0.5 --skip-calibration
```

You can also call `run_full_analysis(...)` from Python with the same named
arguments — no need to edit internals to test a different strategy.

## Files

| File | Role |
|------|------|
| `impact_calibration.py` | Download OHLCV, build proxies, fit `eta`/`alpha`, report R² + per-ticker spread + proxy caveat. |
| `backtest.py` | Backtest a cross-sectional momentum strategy (long-only fixed, or long-short via `--long-short`); **measure annualized return, std dev, Sharpe, max drawdown** + the structural params (turnover, #positions, holding period, ADV) that feed capacity. |
| `analyze_trades.py` | Trade-level diagnosis: dissect the 100 best / 100 worst trades, leg expectancy, hit rates, signal→outcome correlation. This is how the short-leg defect (below) was found. |
| `capacity_model.py` | Single-strategy capacity curve: impact drag, IR, liquidity-adjusted Sharpe, 50%-IR capacity. |
| `multi_strategy.py` | Combined-book capacity vs inter-strategy correlation. |
| `plots.py` | Diagnostic charts (headless). |
| `run_analysis.py` | CLI + `run_full_analysis()` wiring + final summary block. |

## Backtest → performance stats → capacity (how the numbers connect)

`backtest.py` runs a dollar-neutral cross-sectional momentum book (12-1 momentum,
top/bottom 20% each leg, monthly rebalance — all parameterized) and **measures**:

- **Annualized return** — geometric `prod(1+r)^(252/N)-1` and arithmetic `mean·252`
- **Annualized standard deviation** — `std(r, ddof=1)·√252`
- **Sharpe ratio** — `(arithmetic return − rf) / annualized std`
- **Max drawdown**, plus turnover (round trips/yr), avg #positions, avg holding
  period, and representative ADV.

These are **gross of impact** ("paper") statistics — the AUM→0 corner. They are
fed straight into the capacity model (the **arithmetic** return is used as
`annual_alpha` so the backed-out tracking error `alpha/Sharpe` equals the
measured volatility exactly). Any param can be overridden on the CLI; if the
backtested strategy is unprofitable over the window (Sharpe ≤ 0), capacity is
undefined and the run warns + falls back to generic demo params.

> Note: momentum needs history — use `--period 5y` (the 12-1 signal needs ~273
> days before the backtest even starts). Use `--no-backtest` to skip it.

### Diagnosis & fix (found via `analyze_trades.py`)

The original strategy was dollar-neutral long-short. Dissecting 100 winning and
100 losing trades on the 50-name / 5y run revealed:

- **Long leg:** +0.66 total pnl, 59% hit rate — works.
- **Short leg:** **−0.32 total pnl, 43% hit rate — loses money.**
- **77 of the 100 worst trades were shorts**, on beaten-down low-momentum names
  that violently rebounded (mean +9.8% against us = short squeezes).
- The momentum signal itself is correctly signed (signal→return corr +0.12).

So the defect was the **short leg**: shorting low-momentum mega-caps in a
strongly drifting universe bleeds on absolute drift *and* carries a fat
left tail. Removing it (`long_only=True`, now the default) was validated to
**improve risk-adjusted return**, not just raw return:

| | ann. return (geo) | ann. std | Sharpe | max DD |
|---|---|---|---|---|
| long-short (defective) | 8.34% | 12.24% | 0.72 | −17.8% |
| **long-only (fixed)** | **37.28%** | **21.45%** | **1.58** | −22.6% |

Caveat: long-only mega-cap momentum carries market beta, so part of the 37% is
the bull-market period — but the Sharpe nearly doubling (0.72→1.58) confirms the
short leg was destroying risk-adjusted performance. Use `--long-short` to
reproduce the defective book.

## The consequential modeling choices (easy to find, easy to change)

Two functions in `capacity_model.py` drive everything and are deliberately
isolated:

1. **`trade_size_Q(aum, ...)`** — how per-name trade size scales with AUM.
   Convention: `Q = AUM · position_weight / avg_num_positions` (linear in AUM).
   This single function is the biggest driver of the whole capacity curve.

2. **`impact_cost_per_round_trip(...)`** — the round-trip charging convention.

## Cost-accounting conventions (documented, not universal)

- **Impact charged ONCE per round trip.** A round trip = entry leg + exit leg of
  one position. Both legs' notional is included (`2 · per_leg_impact`), charged
  as a single event — not impact-on-entry plus impact-on-exit as two
  independent undiscounted hits.
- **Impact is permanent** — no reversion/recovery credited. Simpler and more
  conservative; a convention, not a universal truth.
- **`annual_turnover` is in ROUND TRIPS PER YEAR.** One round trip already
  covers both legs, so no `/2` fudge.
- **Tracking error is backed out** as `alpha / Sharpe` from the supplied
  zero-impact Sharpe, then held fixed across AUM. Impact reduces net alpha (the
  numerator); liquidity-adjusted Sharpe = `(alpha − drag) / tracking_error`.
- **IR == liquidity-adjusted Sharpe** here (no benchmark specified); they are
  reported from the same formula, never silently diverged.
- **Capacity uses the 50%-IR convention**: AUM where IR first falls to half its
  AUM→0 value, **interpolated** between grid points. Other conventions (impact =
  X% of alpha, an absolute Sharpe floor, …) give different numbers. It is a
  convention, not a unique physical threshold.

## Multi-strategy: the subtlety that's easy to get wrong

**Diversification does not reduce market impact.** Each strategy's trades move
the market identically whether run alone or in a book; every strategy's impact
curve is unchanged. What diversification changes is the **combined tracking
error** (standard portfolio-variance math with correlation ρ).

A consequence the toolkit surfaces explicitly: under the **relative 50%-IR
convention the combined capacity is correlation-invariant** — the crossing
reduces to `drag(A) = 0.5·alpha_comb` and tracking error (the only thing ρ
touches) cancels. The diversification benefit only appears under an **absolute
IR floor**: lower ρ → lower combined TE → higher IR at every AUM → the curve
crosses the fixed floor at a higher AUM. Both conventions are computed and
reported side by side. The benefit is **tracking-error reduction, never impact
reduction**, and "combined > sum of standalone" is **not** guaranteed.

## Outputs

Prints a calibration block (with proxy caveat), a **backtest performance block
(annualized return, std dev, Sharpe, max drawdown)**, a capacity block (with
convention caveat), liquidity-adjusted Sharpe at $10M/$100M/$1B, and the
multi-strategy table. Saves to `outputs/`:
`calibration_fit.png`, `backtest_equity.png`, `ir_vs_aum.png`,
`impact_cost_vs_aum.png`, `liq_sharpe_vs_aum.png`, `multi_strategy_capacity.png`.
