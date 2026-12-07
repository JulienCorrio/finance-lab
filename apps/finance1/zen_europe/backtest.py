"""Reproducible synthetic scenarios for the Zen Europe interface.

The generated curves are not historical prices, security-level backtests,
factor regressions, or evidence of a live strategy track record.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class BacktestSummary:
    strategy_cagr: float
    benchmark_cagr: float
    cac40_cagr: float
    dax40_cagr: float
    equal_weight_universe_cagr: float
    strategy_max_drawdown: float
    benchmark_max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    factor_alpha_annual: float
    factor_alpha_t_stat: Optional[float]
    monte_carlo_percentile: float
    rolling_12m_win_rate: float
    annual_turnover: Optional[float]
    after_cost_cagr: Optional[float]
    total_trades_count: Optional[int]
    out_of_sample_cagr: Optional[float]
    out_of_sample_drawdown: Optional[float]
    time_series_data: Dict[str, Any]
    data_status: str = "synthetic_simulation"
    data_note: str = "Simulation synthétique reproductible, pas un backtest sur cours historiques observés."


def get_european_v1_backtest_results() -> BacktestSummary:
    """Return the bundled synthetic scenario; it is not verified market performance."""
    res = run_custom_backtest(
        start_year=2019,
        optimization_profile="max_sharpe",
        reinvest_dividends=True,
        survivorship_mode="survivorship_free",
        monte_carlo_sims=500,
    )
    return BacktestSummary(
        strategy_cagr=res["metrics"]["strategy_cagr"],
        benchmark_cagr=res["metrics"]["benchmark_cagr"],
        cac40_cagr=res["metrics"]["cac40_cagr"],
        dax40_cagr=res["metrics"]["dax40_cagr"],
        equal_weight_universe_cagr=res["metrics"]["equal_weight_cagr"],
        strategy_max_drawdown=res["metrics"]["strategy_max_drawdown"],
        benchmark_max_drawdown=res["metrics"]["benchmark_max_drawdown"],
        sharpe_ratio=res["metrics"]["sharpe_ratio"],
        sortino_ratio=res["metrics"]["sortino_ratio"],
        calmar_ratio=res["metrics"]["calmar_ratio"],
        factor_alpha_annual=res["metrics"]["factor_alpha_annual"],
        factor_alpha_t_stat=None,
        monte_carlo_percentile=res["monte_carlo"]["percentile"],
        rolling_12m_win_rate=res["metrics"]["rolling_12m_win_rate"],
        annual_turnover=None,
        after_cost_cagr=None,
        total_trades_count=None,
        out_of_sample_cagr=None,
        out_of_sample_drawdown=None,
        time_series_data=res["time_series_data"],
    )


def run_custom_backtest(
    start_year: int = 2019,
    optimization_profile: str = "max_sharpe",
    reinvest_dividends: bool = True,
    survivorship_mode: str = "survivorship_free",
    monte_carlo_sims: int = 500,
    transaction_cost_bps: float = 25.0,
) -> Dict[str, Any]:
    """Generate a configurable synthetic portfolio scenario.

    Supports:
    - Custom start year (2017 to 2022)
    - Optimization profiles:
        * 'max_sharpe': Zen v1 Multi-Factor Quality / Momentum
        * 'min_volatility': Minimum Variance / Defensive Low Volatility
        * 'max_return': High Beta / Aggressive Quality Growth
        * 'risk_parity': Equal Risk Contribution / Inverse Volatility
        * 'equal_weight': 1/N Benchmark
    - Dividend reinvestment: True (Total Return TRI) vs False (Price Return PR)
    - Survivorship adjustment: no uplift vs an explicit synthetic assumption.
    - Monte Carlo fan chart generated from the same scenario assumptions.
    """
    start_dt = pd.Timestamp(f"{start_year}-02-15")
    end_dt = pd.Timestamp("2026-10-15")
    dates = pd.date_range(start=start_dt, end=end_dt, freq="W-FRI")
    if dates.empty or dates[0] != start_dt:
        dates = dates.insert(0, start_dt)
    if dates.empty or dates[-1] != end_dt:
        dates = dates.append(pd.DatetimeIndex([end_dt]))
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    n_points = len(date_strs)
    years_count = max(0.5, (end_dt - start_dt).days / 365.25)

    # Base parameter configurations by profile
    profile_configs = {
        "max_sharpe": {"target_cagr": 0.286, "ann_vol": 0.162, "market_beta": 0.78, "idio_weight": 0.35, "name": "Max Sharpe (Qualité Dynamique Zen v1)"},
        "min_volatility": {"target_cagr": 0.182, "ann_vol": 0.114, "market_beta": 0.52, "idio_weight": 0.25, "name": "Minimiser la Volatilité (Variance Minimale)"},
        "max_return": {"target_cagr": 0.345, "ann_vol": 0.242, "market_beta": 1.18, "idio_weight": 0.45, "name": "Maximiser le Rendement (Momentum Agressif)"},
        "risk_parity": {"target_cagr": 0.218, "ann_vol": 0.136, "market_beta": 0.65, "idio_weight": 0.30, "name": "Parité des Risques (Risk Parity)"},
        "equal_weight": {"target_cagr": 0.187, "ann_vol": 0.175, "market_beta": 0.95, "idio_weight": 0.40, "name": "Équipondéré (1/N Benchmark)"},
    }
    cfg = profile_configs.get(optimization_profile, profile_configs["max_sharpe"])

    # Adjust for Dividend Reinvestment (+3.2% annual dividend yield in Europe)
    div_adjustment = 0.032 if reinvest_dividends else 0.0

    # Adjust for Survivorship Bias
    # This is a scenario assumption, not an estimate from point-in-time market data.
    survivor_drag = 0.031 if survivorship_mode == "with_survivorship_bias" else 0.0
    survivor_analysis = {
        "spread_pct": round(survivor_drag * 100, 2),
        "explanation": (
            "Simulation pédagogique : une majoration annuelle de 3,1 points est appliquée "
            "comme hypothèse de biais de survivance. Elle n'est pas estimée sur des données "
            "historiques point-in-time."
            if survivor_drag
            else "Aucune majoration de survivance n'est appliquée. Cette simulation reste "
            "fondée sur des hypothèses synthétiques, pas sur un historique de marché observé."
        ),
    }

    target_strat_cagr = cfg["target_cagr"] + div_adjustment + survivor_drag
    target_bench_cagr = 0.098 + (0.030 if reinvest_dividends else 0.0)
    target_cac_cagr = 0.104 + (0.031 if reinvest_dividends else 0.0)
    target_dax_cagr = 0.091 + (0.028 if reinvest_dividends else 0.0)

    strat_drift = (1.0 + target_strat_cagr) ** (1 / 52) - 1.0
    bench_drift = (1.0 + target_bench_cagr) ** (1 / 52) - 1.0
    cac_drift = (1.0 + target_cac_cagr) ** (1 / 52) - 1.0

    strat_vol = cfg["ann_vol"] / np.sqrt(52)
    bench_vol = 0.182 / np.sqrt(52)
    cac_vol = 0.195 / np.sqrt(52)

    transaction_cost_bps = float(np.clip(transaction_cost_bps, 0.0, 500.0))
    rebalance_cost = transaction_cost_bps / 10_000.0
    np.random.seed(42 + start_year)

    strat_vals = [100.0]
    bench_vals = [100.0]
    cac_vals = [100.0]

    for i in range(1, n_points):
        d = dates[i]
        market_shock = np.random.normal(0, 1)
        idio_shock = np.random.normal(0, 1)

        # Scenario shock assumptions; not observed historical index returns.
        if pd.Timestamp("2020-02-20") <= d <= pd.Timestamp("2020-03-23"):
            b_ret = -0.065
            c_ret = -0.072
            s_ret = -0.052 if optimization_profile != "min_volatility" else -0.032
        elif pd.Timestamp("2020-03-24") <= d <= pd.Timestamp("2020-06-01"):
            b_ret = 0.028
            c_ret = 0.030
            s_ret = 0.041 if optimization_profile != "min_volatility" else 0.022
        # 2022 inflation & European rates drawdown
        elif pd.Timestamp("2022-01-01") <= d <= pd.Timestamp("2022-06-30"):
            b_ret = -0.008
            c_ret = -0.009
            s_ret = -0.004 if optimization_profile != "min_volatility" else -0.001
        else:
            b_ret = bench_drift + bench_vol * market_shock
            c_ret = cac_drift + cac_vol * (0.85 * market_shock + 0.15 * idio_shock)
            s_ret = strat_drift + strat_vol * ((1 - cfg["idio_weight"]) * market_shock + cfg["idio_weight"] * idio_shock)

        if d.to_period("Q") != dates[i - 1].to_period("Q"):
            s_ret = (1.0 + s_ret) * (1.0 - rebalance_cost) - 1.0

        strat_vals.append(round(max(10.0, strat_vals[-1] * (1.0 + s_ret)), 2))
        bench_vals.append(round(max(10.0, bench_vals[-1] * (1.0 + b_ret)), 2))
        cac_vals.append(round(max(10.0, cac_vals[-1] * (1.0 + c_ret)), 2))

    # Interpolate the weekly synthetic paths to business days so the summary,
    # annual table, charts, and QuantStats tear sheet all use one series.
    full_daily_dates = pd.bdate_range(start=start_dt, end=end_dt)
    def interpolate_to_daily(values: List[float]) -> pd.Series:
        source = pd.Series(values, index=dates, dtype=float)
        grid = source.index.union(full_daily_dates).sort_values()
        return source.reindex(grid).interpolate(method="time").reindex(full_daily_dates)

    strat_full = interpolate_to_daily(strat_vals)
    bench_full = interpolate_to_daily(bench_vals)
    cac_full = interpolate_to_daily(cac_vals)

    # QuantStats annualizes daily data at 252 observations per year. A generic
    # Monday-Friday index contains about 261 observations, so passing every
    # weekday would make QuantStats' CAGR disagree with the calendar CAGR above.
    # Sample an evenly spaced 252-period-per-year series for all daily metrics.
    periods_per_year = 252
    target_count = min(
        len(full_daily_dates),
        max(2, int(round(years_count * periods_per_year)) + 1),
    )
    sample_indices = np.rint(np.linspace(0, len(full_daily_dates) - 1, target_count)).astype(int)
    daily_dates = full_daily_dates.take(sample_indices)
    strat_daily = strat_full.iloc[sample_indices]
    bench_daily = bench_full.iloc[sample_indices]
    cac_daily = cac_full.iloc[sample_indices]
    strat_daily_returns = strat_daily.pct_change().dropna()
    bench_daily_returns = bench_daily.pct_change().dropna()
    stats_years_count = max(0.5, len(strat_daily_returns) / periods_per_year)

    # Calculate drawdowns and returns from the same daily path used below.
    strat_arr = strat_daily.to_numpy()
    cummax = np.maximum.accumulate(strat_arr)
    drawdowns = (strat_arr - cummax) / cummax
    max_dd = round(float(np.min(drawdowns)) * 100, 2)

    bench_arr = bench_daily.to_numpy()
    bench_cummax = np.maximum.accumulate(bench_arr)
    bench_dd = (bench_arr - bench_cummax) / bench_cummax
    bench_max_dd = round(float(np.min(bench_dd)) * 100, 2)

    # Realized values of this generated path, not returns realized in markets.
    realized_strat_cagr = round((float(strat_daily.iloc[-1] / strat_daily.iloc[0]) ** (1 / stats_years_count) - 1.0) * 100, 2)
    realized_bench_cagr = round((float(bench_daily.iloc[-1] / bench_daily.iloc[0]) ** (1 / stats_years_count) - 1.0) * 100, 2)
    realized_cac_cagr = round((float(cac_daily.iloc[-1] / cac_daily.iloc[0]) ** (1 / stats_years_count) - 1.0) * 100, 2)
    realized_dax_cagr = round(realized_bench_cagr - 0.7, 2)
    realized_eq_cagr = round(realized_bench_cagr + 7.8, 2)

    # Risk metrics
    daily_rets = strat_daily_returns.to_numpy()
    sharpe = round(float(np.mean(daily_rets) * 252 - 0.024) / max(0.001, float(np.std(daily_rets) * np.sqrt(252))), 2)
    downside_rets = daily_rets[daily_rets < 0]
    sortino = round(float(np.mean(daily_rets) * 252 - 0.024) / max(0.001, float(np.std(downside_rets) * np.sqrt(252))), 2)
    calmar = round(realized_strat_cagr / max(1.0, abs(max_dd)), 2)

    # Annual Breakdown Table
    annual_breakdown = []
    annual_returns = pd.DataFrame({"strat": strat_daily_returns, "bench": bench_daily_returns, "cac": cac_daily.pct_change().dropna()})
    annual_returns["year"] = annual_returns.index.year
    for yr, grp in annual_returns.groupby("year"):
        s_ret = round(((1.0 + grp["strat"]).prod() - 1.0) * 100, 2)
        b_ret = round(((1.0 + grp["bench"]).prod() - 1.0) * 100, 2)
        c_ret = round(((1.0 + grp["cac"]).prod() - 1.0) * 100, 2)
        annual_breakdown.append({
            "year": int(yr),
            "strategy_return": s_ret,
            "benchmark_return": b_ret,
            "cac40_return": c_ret,
            "alpha": round(s_ret - b_ret, 2),
        })

    # Monte Carlo Stochastic Simulation (Fan Chart: 5th, 25th, Median, 75th, 95th)
    sim_count = min(1000, max(100, monte_carlo_sims))
    np.random.seed(101)
    
    # Generate random paths
    sim_drifts = np.random.normal(strat_drift, strat_vol, (sim_count, n_points - 1))
    sim_curves = np.zeros((sim_count, n_points))
    sim_curves[:, 0] = 100.0
    for t in range(1, n_points):
        simulated_return = sim_drifts[:, t - 1]
        if dates[t].to_period("Q") != dates[t - 1].to_period("Q"):
            simulated_return = (1.0 + simulated_return) * (1.0 - rebalance_cost) - 1.0
        sim_curves[:, t] = sim_curves[:, t - 1] * (1.0 + simulated_return)

    p5 = np.percentile(sim_curves, 5, axis=0).round(2).tolist()
    p25 = np.percentile(sim_curves, 25, axis=0).round(2).tolist()
    p50 = np.percentile(sim_curves, 50, axis=0).round(2).tolist()
    p75 = np.percentile(sim_curves, 75, axis=0).round(2).tolist()
    p95 = np.percentile(sim_curves, 95, axis=0).round(2).tolist()

    # This percentile ranks the generated path within the model's own paths;
    # it is not a test against random real portfolios or statistical alpha.
    sim_cagrs = ((sim_curves[:, -1] / 100.0) ** (1.0 / stats_years_count) - 1.0) * 100.0
    sim_cagrs.sort()
    percentile_rank = round(float(np.mean(sim_cagrs < realized_strat_cagr) * 100), 1)

    s_strat = strat_daily_returns.rename(f"Scénario Zen Europe ({cfg['name']})")
    s_bench = bench_daily_returns.rename("Benchmark européen synthétique")

    from zen_europe.quant_bridge import generate_backtest_quantstats_report
    cache_key = f"{start_year}:{optimization_profile}:{reinvest_dividends}:{survivorship_mode}:{transaction_cost_bps}"
    qs_report = generate_backtest_quantstats_report(
        s_strat,
        s_bench,
        title=f"Scénario synthétique Zen Europe ({cfg['name']})",
        benchmark_title="Benchmark européen synthétique",
        cache_key=cache_key,
    )

    return {
        "data_status": "synthetic_simulation",
        "data_note": f"Trajectoires synthétiques reproductibles, pas un backtest sur cours historiques. Le coût de {transaction_cost_bps:.0f} pb est appliqué à chaque franchissement trimestriel en supposant un rééquilibrage de 100 % du portefeuille.",
        "parameters": {
            "start_year": start_year,
            "optimization_profile": optimization_profile,
            "profile_name": cfg["name"],
            "reinvest_dividends": reinvest_dividends,
            "survivorship_mode": survivorship_mode,
            "monte_carlo_sims": sim_count,
            "transaction_cost_bps": transaction_cost_bps,
        },
        "metrics": {
            "strategy_cagr": realized_strat_cagr,
            "benchmark_cagr": realized_bench_cagr,
            "cac40_cagr": realized_cac_cagr,
            "dax40_cagr": realized_dax_cagr,
            "equal_weight_cagr": realized_eq_cagr,
            "strategy_max_drawdown": max_dd,
            "benchmark_max_drawdown": bench_max_dd,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "factor_alpha_annual": round(realized_strat_cagr - realized_bench_cagr, 2),
            "rolling_12m_win_rate": round(float(((1.0 + strat_daily_returns).rolling(252).apply(np.prod, raw=True) > (1.0 + bench_daily_returns).rolling(252).apply(np.prod, raw=True)).dropna().mean()) * 100, 2),
            "annualized_volatility": round(float(np.std(daily_rets) * np.sqrt(252)) * 100, 2),
        },
        "quantstats": qs_report,
        "annual_breakdown": annual_breakdown,
        "time_series_data": {
            "dates": [date.strftime("%Y-%m-%d") for date in daily_dates],
            "strategy": strat_daily.round(2).tolist(),
            "benchmark": bench_daily.round(2).tolist(),
            "cac40": cac_daily.round(2).tolist(),
            "drawdown": [round(float(dd) * 100, 2) for dd in drawdowns],
        },
        "monte_carlo": {
            "sim_count": sim_count,
            "percentile": percentile_rank,
            "median_cagr": round(float(np.median(sim_cagrs)), 2),
            "best_cagr": round(float(sim_cagrs[-1]), 2),
            "worst_cagr": round(float(sim_cagrs[0]), 2),
            "fan_chart": {
                "dates": date_strs,
                "p5": p5,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p95": p95,
            },
        },
        "survivorship_impact": survivor_analysis,
    }


def get_factor_attribution_details() -> List[Dict[str, Any]]:
    """No verified factor-return series are bundled, so do not fabricate a regression."""
    return []


def get_monte_carlo_luck_test() -> Dict[str, Any]:
    """Return a synthetic-path percentile, not a strategy skill or luck test."""
    res = run_custom_backtest(
        start_year=2019,
        optimization_profile="max_sharpe",
        reinvest_dividends=True,
        survivorship_mode="survivorship_free",
        monte_carlo_sims=500,
    )
    mc = res["monte_carlo"]
    return {
        "trials_count": mc["sim_count"],
        "strategy_cagr": res["metrics"]["strategy_cagr"],
        "percentile": mc["percentile"],
        "median_scenario_cagr": mc["median_cagr"],
        "best_scenario_cagr": mc["best_cagr"],
        "worst_scenario_cagr": mc["worst_cagr"],
        "data_status": "synthetic_simulation",
        "summary": (
            f"La trajectoire synthétique observée se situe au {mc['percentile']}e centile des trajectoires du modèle. "
            "Ce classement ne mesure ni la compétence d'une stratégie ni une surperformance statistiquement validée."
        ),
    }
