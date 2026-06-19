"""
multi_strategy.py
=================

Combine several strategies into one book and compute the COMBINED capacity under
the 50%-IR convention, as a function of the inter-strategy correlation.

------------------------------------------------------------------------------
THE ONE THING THIS MODULE MUST NOT GET WRONG
------------------------------------------------------------------------------
Diversification does NOT reduce market impact. Each strategy's trades still move
the market by exactly as much whether or not it is run alongside other
strategies. The impact cost curve of any individual strategy is UNCHANGED by
diversification.

What diversification DOES change is the combined book's TRACKING ERROR. By
standard portfolio-variance math, combining strategies with correlation < 1
gives a combined tracking error smaller than the capital-weighted sum of the
individual tracking errors. A lower combined tracking error raises the combined
Sharpe/IR for any given net alpha, which pushes the 50%-IR threshold out to a
HIGHER combined AUM.

So the benefit, when it exists, flows through TRACKING-ERROR REDUCTION, not
through any reduction in impact. This module is built to make that mechanism
explicit and to NOT imply impact is diversified away.

Also note: "combined capacity > sum of standalone capacities" is NOT generally
true. Whether it holds depends on correlation and on how impact drag aggregates.
We compute it honestly and let the numbers fall where they do.
------------------------------------------------------------------------------
"""

from __future__ import annotations

import dataclasses

import numpy as np

from capacity_model import annual_impact_drag, _find_capacity_50pct_ir


@dataclasses.dataclass
class StrategySpec:
    """Parameters for one strategy in the combined book.

    All units match capacity_model.build_capacity_curve. `weight` is the
    fraction of total combined AUM allocated to this strategy (the weights of all
    strategies in a book should sum to 1.0).
    """

    name: str
    annual_alpha: float          # decimal, gross of impact
    annual_sharpe: float         # gross Sharpe (used to back out tracking error)
    annual_turnover: float       # round trips / year
    avg_num_positions: float     # count
    avg_holding_period_days: float
    adv_usd: float               # representative ADV per name, USD
    eta: float                   # impact scale (proxy)
    alpha: float                 # impact exponent (proxy)
    weight: float = 1.0          # fraction of combined AUM
    position_weight: float = 1.0


@dataclasses.dataclass
class CombinedCapacityResult:
    correlation: float
    aum_grid: np.ndarray                  # COMBINED book AUM, USD
    combined_ir: np.ndarray               # combined IR vs combined AUM
    combined_ir_zero: float
    combined_capacity: float              # 50%-IR (RELATIVE) convention, USD
    combined_capacity_at_floor: float     # absolute-IR-floor convention, USD
    ir_floor: float                       # the absolute floor used (nan if none)
    standalone_capacities: dict[str, float]
    sum_of_standalone: float
    combined_tracking_error_frac: float   # TE as a fraction of combined alpha base
    specs: list[StrategySpec]


def _tracking_error(spec: StrategySpec) -> float:
    """Back out a strategy's tracking error: TE = alpha / Sharpe (decimal)."""
    return spec.annual_alpha / spec.annual_sharpe


def _crossing_below(aum_grid: np.ndarray, ir: np.ndarray, level: float) -> float:
    """First AUM where `ir` falls to/through an ABSOLUTE `level`, log-AUM
    interpolated. nan if never reached; aum_grid[0] if already below at the
    smallest AUM. (Companion to capacity_model._find_capacity_50pct_ir, which
    uses a RELATIVE threshold.)"""
    if ir[0] <= level:
        return float(aum_grid[0])
    if ir[-1] > level:
        return float("nan")
    i = int(np.where(ir <= level)[0][0])
    x0, x1 = np.log10(aum_grid[i - 1]), np.log10(aum_grid[i])
    y0, y1 = ir[i - 1], ir[i]
    frac = (level - y0) / (y1 - y0)
    return float(10 ** (x0 + frac * (x1 - x0)))


def combined_capacity(
    specs: list[StrategySpec],
    *,
    correlation: float = 0.1,
    ir_floor: float | None = None,
    aum_min: float = 1e6,
    aum_max: float = 1e10,
    n_points: int = 120,
) -> CombinedCapacityResult:
    """Compute combined-book IR vs combined AUM and capacity under TWO conventions.

    IMPORTANT subtlety about the relative 50%-IR convention
    -------------------------------------------------------
    Combined IR(A) = (alpha_comb - drag(A)) / sigma_comb, and the relative
    threshold is 0.5 * IR(A->0) = 0.5 * alpha_comb / sigma_comb. Setting them
    equal gives drag(A) = 0.5 * alpha_comb -- sigma_comb CANCELS. Correlation
    only enters through sigma_comb, so the 50%-IR (RELATIVE) capacity is
    *correlation-invariant by construction*. Diversification raises IR at every
    AUM, but it raises the zero-AUM IR by the same factor, so the relative
    crossing does not move.

    To actually expose the diversification benefit you need an ABSOLUTE IR floor
    (a fixed IR level you are unwilling to drop below, the same for every
    correlation). Under an absolute floor, lower correlation -> lower
    sigma_comb -> higher IR(A) everywhere -> the curve crosses the FIXED floor
    at a higher AUM -> higher capacity. That is the mechanism the toolkit
    demonstrates via `ir_floor`. The benefit is TE reduction, never impact
    reduction.

    Compute combined-book IR vs combined AUM and the 50%-IR capacity.

    Model
    -----
    Let total combined AUM = A, and strategy i get capital w_i * A.

    1. IMPACT (NOT diversified). Strategy i trades its own w_i*A using its own
       impact model, producing a dollar drag:
           drag_usd_i(A) = annual_impact_drag(w_i*A, ...) * (w_i*A)
       The combined dollar drag is the plain SUM of per-strategy dollar drags --
       no correlation term, because impact does not net across strategies.
       Combined fractional drag = sum_i drag_usd_i(A) / A.

    2. GROSS ALPHA (capital-weighted). Combined gross alpha (fraction of A) is
           alpha_comb = sum_i w_i * alpha_i.

    3. TRACKING ERROR (diversified via correlation). Treat each strategy's return
       as having volatility (tracking error) TE_i = alpha_i / Sharpe_i. The
       combined book's tracking error, as a fraction of combined AUM, uses the
       standard portfolio-variance formula with a single off-diagonal
       correlation rho:
           sigma_comb^2 = sum_i (w_i TE_i)^2
                        + sum_{i!=j} rho * (w_i TE_i)(w_j TE_j)
       This is the ONLY place correlation enters, and it lowers sigma_comb when
       rho < 1, raising combined IR.

    4. COMBINED IR(A) = (alpha_comb - combined_fractional_drag(A)) / sigma_comb.
       The numerator's drag grows with A; sigma_comb is constant in A (set by the
       weights, the TEs, and rho). Capacity is the 50%-IR crossing of this curve.

    The tracking error is independent of A, so combined_ir_zero =
    alpha_comb / sigma_comb (the drag-free limit).

    Parameters
    ----------
    correlation : float
        Single pairwise correlation applied to every off-diagonal pair. (For a
        full matrix, generalize sigma_comb; a scalar rho is the documented
        default here.) DIMENSIONLESS in (-1, 1).
    ir_floor : float or None
        Absolute IR floor for the second (correlation-sensitive) capacity
        convention. If None, no absolute-floor capacity is computed
        (combined_capacity_at_floor = nan). Typically set by the caller to a
        fixed level (e.g. 50% of the fully-correlated book's gross IR) so the
        diversification benefit is visible across correlations.
    aum_min, aum_max, n_points : grid controls for COMBINED AUM.

    Returns
    -------
    CombinedCapacityResult
    """
    weights = np.array([s.weight for s in specs], dtype=float)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(
            f"strategy weights must sum to 1.0, got {weights.sum():.4f}. "
            "These are fractions of combined AUM."
        )

    aum_grid = np.logspace(np.log10(aum_min), np.log10(aum_max), n_points)

    # (2) combined gross alpha, fraction of combined AUM
    alpha_comb = float(sum(s.weight * s.annual_alpha for s in specs))

    # (3) combined tracking error via portfolio-variance with scalar rho
    wte = np.array([s.weight * _tracking_error(s) for s in specs])  # w_i * TE_i
    var = float(np.sum(wte ** 2))
    for i in range(len(specs)):
        for j in range(len(specs)):
            if i != j:
                var += correlation * wte[i] * wte[j]
    sigma_comb = float(np.sqrt(max(var, 0.0)))
    if sigma_comb <= 0:
        raise ValueError("combined tracking error collapsed to <= 0; check inputs/rho.")

    # (1) combined fractional impact drag at each combined-AUM point
    combined_drag_frac = np.zeros_like(aum_grid)
    for s in specs:
        strat_aum = s.weight * aum_grid
        drag_frac_i = annual_impact_drag(
            strat_aum, eta=s.eta, alpha=s.alpha, adv_usd=s.adv_usd,
            avg_num_positions=s.avg_num_positions, annual_turnover=s.annual_turnover,
            position_weight=s.position_weight,
        )
        drag_usd_i = drag_frac_i * strat_aum          # dollars of drag
        combined_drag_frac += drag_usd_i / aum_grid   # back to fraction of combined AUM

    # (4) combined IR curve and capacity (relative 50%-IR; correlation-invariant)
    combined_ir = (alpha_comb - combined_drag_frac) / sigma_comb
    combined_ir_zero = alpha_comb / sigma_comb
    comb_cap = _find_capacity_50pct_ir(aum_grid, combined_ir, combined_ir_zero)

    # (4b) absolute-IR-floor capacity (correlation-sensitive); see docstring.
    if ir_floor is not None:
        comb_cap_floor = _crossing_below(aum_grid, combined_ir, ir_floor)
        floor_used = float(ir_floor)
    else:
        comb_cap_floor = float("nan")
        floor_used = float("nan")

    # standalone capacities (each strategy run alone, at its OWN AUM)
    standalone = {}
    for s in specs:
        sa_grid = np.logspace(np.log10(aum_min), np.log10(aum_max), n_points)
        te_i = _tracking_error(s)
        drag_i = annual_impact_drag(
            sa_grid, eta=s.eta, alpha=s.alpha, adv_usd=s.adv_usd,
            avg_num_positions=s.avg_num_positions, annual_turnover=s.annual_turnover,
            position_weight=s.position_weight,
        )
        ir_i = (s.annual_alpha - drag_i) / te_i
        ir0_i = s.annual_alpha / te_i
        standalone[s.name] = _find_capacity_50pct_ir(sa_grid, ir_i, ir0_i)

    sum_standalone = float(np.nansum(list(standalone.values())))

    return CombinedCapacityResult(
        correlation=correlation,
        aum_grid=aum_grid,
        combined_ir=combined_ir,
        combined_ir_zero=combined_ir_zero,
        combined_capacity=comb_cap,
        combined_capacity_at_floor=comb_cap_floor,
        ir_floor=floor_used,
        standalone_capacities=standalone,
        sum_of_standalone=sum_standalone,
        combined_tracking_error_frac=sigma_comb,
        specs=specs,
    )


def default_three_strategies(
    *,
    eta: float,
    alpha: float,
    adv_usd: float,
    base_alpha: float = 0.08,
    base_sharpe: float = 1.2,
) -> list[StrategySpec]:
    """Three synthetic strategies: fast, medium, slow (differ in turnover /
    holding period), equal-weighted at 1/3 each.

    They share the proxy-calibrated eta/alpha and the representative ADV; only
    their trading frequency (and thus turnover) and a modest alpha/Sharpe spread
    differ -- enough to make the diversification mechanism visible.
    """
    return [
        StrategySpec(
            name="fast (5d hold)", annual_alpha=base_alpha, annual_sharpe=base_sharpe,
            annual_turnover=252 / 5, avg_num_positions=50, avg_holding_period_days=5,
            adv_usd=adv_usd, eta=eta, alpha=alpha, weight=1 / 3,
        ),
        StrategySpec(
            name="medium (20d hold)", annual_alpha=base_alpha * 0.9,
            annual_sharpe=base_sharpe * 1.05, annual_turnover=252 / 20,
            avg_num_positions=50, avg_holding_period_days=20,
            adv_usd=adv_usd, eta=eta, alpha=alpha, weight=1 / 3,
        ),
        StrategySpec(
            name="slow (60d hold)", annual_alpha=base_alpha * 0.8,
            annual_sharpe=base_sharpe * 1.1, annual_turnover=252 / 60,
            avg_num_positions=50, avg_holding_period_days=60,
            adv_usd=adv_usd, eta=eta, alpha=alpha, weight=1 / 3,
        ),
    ]


def print_multi_strategy_summary(results: list[CombinedCapacityResult]) -> None:
    """Print combined-vs-sum capacity across correlation scenarios, plus the
    precise mechanism statement."""
    print("=" * 78)
    print("MULTI-STRATEGY COMBINED CAPACITY")
    print("=" * 78)
    if results:
        print("  Standalone capacities (50%-IR convention, each run alone):")
        for name, cap in results[0].standalone_capacities.items():
            cap_str = f"${cap:,.0f}" if not np.isnan(cap) else "> grid max"
            print(f"    {name:<22}: {cap_str}")
        print(f"    {'SUM of standalone':<22}: ${results[0].sum_of_standalone:,.0f}")
    floor = results[0].ir_floor if results else float("nan")
    print("-" * 78)
    print("  Combined book capacity vs inter-strategy correlation:")
    print(f"    {'rho':>5} | {'combined TE':>11} | {'combIR0':>8} | "
          f"{'cap (50%-IR rel.)':>18} | {'cap (abs floor)':>16}")
    for r in results:
        rel = f"${r.combined_capacity:,.0f}" if not np.isnan(r.combined_capacity) else "> grid max"
        absf = (f"${r.combined_capacity_at_floor:,.0f}"
                if not np.isnan(r.combined_capacity_at_floor) else "> grid max")
        print(f"    {r.correlation:>5.2f} | {r.combined_tracking_error_frac:>10.4%} | "
              f"{r.combined_ir_zero:>8.3f} | {rel:>18} | {absf:>16}")
    if not np.isnan(floor):
        print(f"    (absolute IR floor = {floor:.3f}, held fixed across rho)")
    print("-" * 78)
    print("  MECHANISM (read carefully):")
    print("  * The 50%-IR RELATIVE capacity is CORRELATION-INVARIANT by")
    print("    construction: the crossing reduces to drag(A)=0.5*alpha_comb, and")
    print("    tracking error (the only thing rho changes) cancels. So that")
    print("    column is identical across rho -- this is correct, not a bug.")
    print("  * The diversification benefit shows up under an ABSOLUTE IR floor:")
    print("    lower rho -> lower COMBINED TRACKING ERROR (portfolio-variance")
    print("    math) -> higher combined IR at every AUM -> the curve crosses the")
    print("    FIXED floor at a HIGHER AUM. That is the 'cap (abs floor)' column.")
    print("  * The benefit is entirely TRACKING-ERROR REDUCTION. Diversification")
    print("    does NOT reduce any strategy's market impact -- each strategy's")
    print("    trades cost exactly the same whether run alone or in the book.")
    print("  * 'Combined > sum of standalone' is NOT guaranteed; it depends on")
    print("    rho, the floor, and how the (undiversified) drag aggregates.")
    print("=" * 78)
