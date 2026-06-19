"""
capacity_model.py
=================

Model how a systematic strategy's information ratio / liquidity-adjusted Sharpe
degrades as AUM grows, via market-impact cost, and find a capacity estimate.

The two MOST CONSEQUENTIAL and MOST DEBATABLE modeling choices live here and are
deliberately isolated into small, named, inspectable functions so they are easy
to find and change:

  1. trade_size_Q(...)            -- how the average single-name trade size Q
                                      scales with AUM. This single function
                                      drives the entire shape of the capacity
                                      curve.

  2. impact_cost_per_round_trip() -- the round-trip impact-charging convention
                                      (charged ONCE per round trip, permanent,
                                      no reversion).

Everything else is bookkeeping around those two.

------------------------------------------------------------------------------
COST-ACCOUNTING CONVENTIONS (fixed for this toolkit; documented, not universal)
------------------------------------------------------------------------------
* Impact is charged ONCE per round trip. A round trip = one entry leg + one
  exit leg on the same position. We do NOT charge impact on entry and again on
  exit as two independent undiscounted hits. Instead we model the cost of
  putting on AND taking off the position as a single round-trip charge whose
  size is driven by the per-leg trade size Q (see impact_cost_per_round_trip
  for exactly how the two legs enter the charge).

* Impact is PERMANENT: no price reversion / recovery is credited back. This is
  the simpler and more conservative convention. It is a CONVENTION, not a
  universal truth -- real impact has a transient component that partially
  reverts.

* annual_turnover is expressed in ROUND TRIPS PER YEAR (see docstrings). It is
  NOT "dollars traded per year / AUM" and needs no /2 fudge here: one round trip
  already accounts for both legs.
------------------------------------------------------------------------------
"""

from __future__ import annotations

import dataclasses

import numpy as np


# --------------------------------------------------------------------------- #
#  MODELING CHOICE #1: how the per-name trade size Q scales with AUM.
#  THIS IS THE SINGLE BIGGEST DRIVER OF THE CAPACITY CURVE. Keep it obvious.
# --------------------------------------------------------------------------- #
def trade_size_Q(
    aum: np.ndarray | float,
    *,
    avg_num_positions: float,
    position_weight: float = 1.0,
) -> np.ndarray | float:
    """Average single-name trade size Q (in dollars) at a given AUM.

    Convention used here:

        Q = AUM * position_weight / avg_num_positions

    i.e. the book is spread across `avg_num_positions` roughly equal-weighted
    names, and each name's trade is that fraction of AUM. `position_weight`
    defaults to 1.0 meaning "fully invested, equal weight"; set it < 1 for a
    book that holds cash or > 1 for leverage applied to the per-name notional.

    Q scales LINEARLY in AUM under this convention -- doubling AUM doubles every
    trade. That linearity, combined with the alpha<1 impact exponent, is what
    makes impact drag grow sub-linearly per dollar but still unboundedly in
    aggregate. If a strategy instead capped per-name notional or added names as
    it grew, THIS function is where you would encode that, and the capacity
    curve would change accordingly.

    Units
    -----
    aum               : USD
    avg_num_positions : count (dimensionless)
    position_weight   : dimensionless fraction of AUM per "slot"
    returns Q         : USD per single-name trade (one leg)
    """
    return aum * position_weight / avg_num_positions


# --------------------------------------------------------------------------- #
#  MODELING CHOICE #2: the round-trip impact-charging convention.
# --------------------------------------------------------------------------- #
def impact_cost_per_round_trip(
    aum: np.ndarray | float,
    *,
    eta: float,
    alpha: float,
    adv_usd: float,
    avg_num_positions: float,
    position_weight: float = 1.0,
) -> np.ndarray | float:
    """Round-trip impact cost as a FRACTION OF THE TRADED NOTIONAL.

    Steps
    -----
    1. Q     = trade_size_Q(aum, ...)                 -- USD per leg.
    2. part  = Q / adv_usd                            -- participation ratio,
               dimensionless (proxy 'trade size / ADV').
    3. per_leg_impact = eta * part**alpha             -- fractional price impact
               of executing ONE leg (entry or exit), as a fraction of price.
               This uses the calibrated power law from impact_calibration.py.

    Round-trip charging convention
    ------------------------------
    A round trip has two legs (entry + exit), each of size ~Q and each incurring
    ~per_leg_impact. We charge BOTH legs but as a SINGLE round-trip event (we do
    not separately compound or discount them):

        round_trip_impact_fraction = 2 * per_leg_impact

    The factor of 2 is "both legs' notional is included in the round-trip
    definition" -- it is NOT impact-on-entry-plus-impact-on-exit-as-two-
    independent-strategies. It is one charge that happens to span two legs of
    equal size. Impact is permanent (no reversion credited).

    Interpretation of the return value
    -----------------------------------
    The returned number is a FRACTION OF THE PER-LEG NOTIONAL (Q). Because both
    legs have notional ~Q, "2 * per_leg_impact as a fraction of Q" is the natural
    per-round-trip cost rate that, when multiplied by annual turnover measured in
    round trips, yields the annualized cost as a fraction of AUM (see
    annual_impact_drag). Multiply by 1e4 for bps.

    Units
    -----
    returns : dimensionless fraction (cost per round trip, per unit Q notional).
    """
    q = trade_size_Q(aum, avg_num_positions=avg_num_positions, position_weight=position_weight)
    participation = q / adv_usd
    per_leg_impact = eta * np.power(participation, alpha)
    return 2.0 * per_leg_impact


def annual_impact_drag(
    aum: np.ndarray | float,
    *,
    eta: float,
    alpha: float,
    adv_usd: float,
    avg_num_positions: float,
    annual_turnover: float,
    position_weight: float = 1.0,
) -> np.ndarray | float:
    """Annualized return drag from impact, as a FRACTION OF AUM (decimal).

        drag = impact_cost_per_round_trip(AUM) * annual_turnover

    where annual_turnover is in ROUND TRIPS PER YEAR. Each round trip is charged
    once (both legs already inside impact_cost_per_round_trip). Multiply by 1e4
    for bps.

    Why this is a fraction of AUM
    -----------------------------
    impact_cost_per_round_trip returns a cost rate per unit of per-name notional
    Q, and Q is the per-name slice of AUM. Aggregating one round trip across the
    whole book costs (rate * Q * num_positions) USD ~= rate * AUM USD, i.e. a
    fraction `rate` of AUM per round trip. Times round-trips-per-year gives the
    annual fraction-of-AUM drag.

    Units
    -----
    annual_turnover : round trips per year (1/year)
    returns         : dimensionless fraction of AUM per year
    """
    rt_cost = impact_cost_per_round_trip(
        aum, eta=eta, alpha=alpha, adv_usd=adv_usd,
        avg_num_positions=avg_num_positions, position_weight=position_weight,
    )
    return rt_cost * annual_turnover


@dataclasses.dataclass
class CapacityCurve:
    """Result of sweeping the capacity model across an AUM grid.

    All return-like quantities are decimals (fraction), not percent or bps.
    """

    aum_grid: np.ndarray            # USD, log-spaced
    Q: np.ndarray                   # USD per-name trade size at each AUM
    participation: np.ndarray       # Q/ADV at each AUM (dimensionless)
    impact_drag: np.ndarray         # annual drag, fraction of AUM
    net_alpha: np.ndarray           # annual_alpha - impact_drag, fraction
    ir: np.ndarray                  # information ratio at each AUM
    liq_sharpe: np.ndarray          # liquidity-adjusted Sharpe (== ir here)
    tracking_error: float           # backed out from alpha/sharpe, fraction
    ir_zero: float                  # IR as AUM -> 0
    capacity_aum: float             # 50%-IR convention capacity, USD
    # echo of inputs for reporting
    annual_alpha: float
    annual_sharpe: float
    annual_turnover: float
    avg_num_positions: float
    avg_holding_period_days: float
    adv_usd: float
    eta: float
    alpha: float
    position_weight: float


def build_capacity_curve(
    *,
    eta: float,
    alpha: float,
    annual_alpha: float,
    annual_sharpe: float,
    annual_turnover: float,
    avg_num_positions: float,
    avg_holding_period_days: float,
    adv_usd: float,
    position_weight: float = 1.0,
    aum_min: float = 1e6,
    aum_max: float = 1e10,
    n_points: int = 80,
) -> CapacityCurve:
    """Sweep AUM and compute impact drag, IR, and liquidity-adjusted Sharpe.

    Parameters (ALL units explicit; no silent assumptions)
    ------------------------------------------------------
    eta : float
        Power-law impact scale (fraction of price at participation==1), from
        impact_calibration. DIMENSIONLESS fraction.
    alpha : float
        Power-law impact exponent. DIMENSIONLESS.
    annual_alpha : float
        Gross (zero-impact) expected annual excess return. DECIMAL
        (0.08 == 8%/yr).
    annual_sharpe : float
        Gross (zero-impact) annual Sharpe ratio. DIMENSIONLESS. Used only to
        back out the tracking error -- see below.
    annual_turnover : float
        Portfolio turnover in ROUND TRIPS PER YEAR (1/year). One round trip =
        entry + exit of a position. (e.g. a 20-trading-day holding period with
        always-invested capital implies ~ 252/20 ~ 12.6 round trips/yr.)
    avg_num_positions : float
        Average number of concurrent positions. count.
    avg_holding_period_days : float
        Average holding period in trading days. Reported / used for consistency
        checks; turnover is taken from `annual_turnover` directly so the two can
        be supplied independently.
    adv_usd : float
        Representative average daily DOLLAR volume PER NAME, in USD. For the
        generic demo this is a single representative liquidity assumption shared
        by all names; for a real strategy supply a per-name or universe-weighted
        ADV. THIS IS AN EXPLICIT ASSUMPTION, not a hidden constant.
    position_weight : float
        Fraction of AUM per position slot (see trade_size_Q). Default 1.0.
    aum_min, aum_max : float
        AUM grid bounds in USD. Default $1M .. $10B.
    n_points : int
        Number of log-spaced grid points.

    Tracking-error derivation (stated explicitly)
    ---------------------------------------------
        Sharpe = alpha / tracking_error   =>   tracking_error = alpha / Sharpe
    We BACK OUT the tracking error from the supplied zero-impact alpha and
    Sharpe, then hold it FIXED across AUM. Impact reduces the *numerator*
    (net alpha) but is assumed not to change the strategy's return volatility,
    so liquidity-adjusted Sharpe = net_alpha / tracking_error.

    IR vs Sharpe
    ------------
    With no explicit benchmark specified, we treat the information ratio and the
    (liquidity-adjusted) Sharpe ratio as THE SAME quantity and report both from
    the same formula. They are not silently diverged.

    Returns
    -------
    CapacityCurve
    """
    if annual_sharpe <= 0:
        raise ValueError("annual_sharpe must be positive to back out tracking error.")

    # tracking_error backed out from gross alpha & Sharpe, held fixed vs AUM.
    tracking_error = annual_alpha / annual_sharpe

    aum_grid = np.logspace(np.log10(aum_min), np.log10(aum_max), n_points)

    q = trade_size_Q(aum_grid, avg_num_positions=avg_num_positions,
                     position_weight=position_weight)
    participation = q / adv_usd
    impact_drag = annual_impact_drag(
        aum_grid, eta=eta, alpha=alpha, adv_usd=adv_usd,
        avg_num_positions=avg_num_positions, annual_turnover=annual_turnover,
        position_weight=position_weight,
    )
    net_alpha = annual_alpha - impact_drag
    ir = net_alpha / tracking_error
    liq_sharpe = ir  # same quantity, no benchmark distinction

    # IR as AUM -> 0: impact drag -> 0, so IR -> annual_alpha / tracking_error
    # which equals the supplied gross Sharpe. Compute from the limit, not grid[0].
    ir_zero = annual_alpha / tracking_error

    capacity_aum = _find_capacity_50pct_ir(aum_grid, ir, ir_zero)

    return CapacityCurve(
        aum_grid=aum_grid,
        Q=q,
        participation=participation,
        impact_drag=impact_drag,
        net_alpha=net_alpha,
        ir=ir,
        liq_sharpe=liq_sharpe,
        tracking_error=tracking_error,
        ir_zero=ir_zero,
        capacity_aum=capacity_aum,
        annual_alpha=annual_alpha,
        annual_sharpe=annual_sharpe,
        annual_turnover=annual_turnover,
        avg_num_positions=avg_num_positions,
        avg_holding_period_days=avg_holding_period_days,
        adv_usd=adv_usd,
        eta=eta,
        alpha=alpha,
        position_weight=position_weight,
    )


def _find_capacity_50pct_ir(
    aum_grid: np.ndarray, ir: np.ndarray, ir_zero: float
) -> float:
    """AUM at which IR first falls to 50% of its AUM->0 value.

    Uses LINEAR INTERPOLATION IN log10(AUM) between the bracketing grid points
    rather than snapping to the nearest grid point. Returns np.nan if IR never
    drops to the threshold within the grid (capacity beyond aum_max), and
    aum_grid[0] if it is already below threshold at the smallest AUM.

    '50%-IR convention' is ONE choice. Others (impact == X% of alpha, IR drop to
    some absolute floor, etc.) give different numbers. This is a convention, not
    a unique physical threshold.
    """
    threshold = 0.5 * ir_zero

    if ir[0] <= threshold:
        return float(aum_grid[0])
    if ir[-1] > threshold:
        return float("nan")  # capacity beyond the grid's upper bound

    # find first index where ir crosses below threshold
    below = np.where(ir <= threshold)[0]
    i = int(below[0])
    x0, x1 = np.log10(aum_grid[i - 1]), np.log10(aum_grid[i])
    y0, y1 = ir[i - 1], ir[i]
    # linear interpolation in log-AUM space for the crossing
    frac = (threshold - y0) / (y1 - y0)
    x_cross = x0 + frac * (x1 - x0)
    return float(10 ** x_cross)


def liquidity_adjusted_sharpe_at(curve: CapacityCurve, aum: float) -> dict[str, float]:
    """Interpolate the curve to report metrics at a specific AUM.

    Returns a dict with impact_drag (bps), net_alpha (decimal), and the
    liquidity-adjusted Sharpe at that AUM (log-interpolated in AUM).
    """
    logx = np.log10(curve.aum_grid)
    lx = np.log10(aum)
    drag = float(np.interp(lx, logx, curve.impact_drag))
    sharpe = float(np.interp(lx, logx, curve.liq_sharpe))
    net = float(np.interp(lx, logx, curve.net_alpha))
    return {
        "aum": aum,
        "impact_drag_bps": drag * 1e4,
        "net_alpha": net,
        "liq_sharpe": sharpe,
    }


def print_capacity_summary(curve: CapacityCurve) -> None:
    """Human-readable capacity report with the convention caveat attached."""
    print("=" * 78)
    print("STRATEGY CAPACITY MODEL")
    print("=" * 78)
    print("  Inputs:")
    print(f"    gross annual alpha     : {curve.annual_alpha:.4%}")
    print(f"    gross annual Sharpe    : {curve.annual_sharpe:.2f}")
    print(f"    => tracking error      : {curve.tracking_error:.4%}  "
          f"(backed out as alpha/Sharpe)")
    print(f"    annual turnover        : {curve.annual_turnover:.2f} round trips/yr")
    print(f"    avg num positions      : {curve.avg_num_positions:.0f}")
    print(f"    avg holding period     : {curve.avg_holding_period_days:.1f} trading days")
    print(f"    representative ADV/name : ${curve.adv_usd:,.0f} (EXPLICIT assumption)")
    print(f"    position weight/slot   : {curve.position_weight:.2f}")
    print(f"    impact eta / alpha     : {curve.eta:.6f} / {curve.alpha:.4f} (proxy)")
    print("-" * 78)
    print(f"  IR (AUM -> 0)            : {curve.ir_zero:.3f}")
    if np.isnan(curve.capacity_aum):
        print(f"  Capacity (50%-IR conv.)  : > ${curve.aum_grid[-1]:,.0f} "
              f"(IR never halves within grid)")
    else:
        print(f"  Capacity (50%-IR conv.)  : ${curve.capacity_aum:,.0f}")
    print("-" * 78)
    print("  Liquidity-adjusted Sharpe at illustrative AUM levels:")
    for level in (1e7, 1e8, 1e9):
        if level < curve.aum_grid[0] or level > curve.aum_grid[-1]:
            continue
        m = liquidity_adjusted_sharpe_at(curve, level)
        print(f"    ${level:>13,.0f} : Sharpe {m['liq_sharpe']:.3f}, "
              f"impact drag {m['impact_drag_bps']:7.1f} bps, "
              f"net alpha {m['net_alpha']:.4%}")
    print("-" * 78)
    print("  CONVENTION CAVEAT: 'Capacity' above uses the 50%-IR convention")
    print("  (AUM where IR falls to half its small-AUM value). Other reasonable")
    print("  conventions -- e.g. 'impact = 25% of gross alpha', or an absolute")
    print("  Sharpe floor -- yield DIFFERENT capacity numbers. This is a chosen")
    print("  convention, not a unique physical liquidity ceiling.")
    print("=" * 78)
