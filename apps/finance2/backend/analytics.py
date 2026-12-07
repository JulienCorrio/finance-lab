"""
Analytics and QuantStats Integration module.
Calculates risk-adjusted performance metrics, generates full QuantStats HTML reports,
and prepares interactive chart payloads.
"""

import os
import uuid
import logging
from html import escape
from threading import Lock
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend for macOS and web servers
import pandas as pd
import numpy as np

# Ensure QuantStats imports cleanly even when IPython is not installed
try:
    import IPython  # noqa: F401
except ImportError:
    import sys
    from types import ModuleType
    _ipython = ModuleType("IPython")
    _core = ModuleType("IPython.core")
    _display = ModuleType("IPython.core.display")
    _display.display = lambda *args, **kwargs: None
    _display.HTML = lambda html="": html
    _core.display = _display
    _ipython.core = _core
    _ipython.display = _display
    sys.modules["IPython"] = _ipython
    sys.modules["IPython.core"] = _core
    sys.modules["IPython.core.display"] = _display
    sys.modules["IPython.display"] = _display

import quantstats as qs
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")
REPORT_PLOT_LOCK = Lock()


class PortfolioAnalytics:
    @staticmethod
    def calculate_metrics(
        equity_series: pd.Series,
        daily_returns: pd.Series,
        benchmark_returns: pd.Series,
        trades: list,
        initial_capital: float = 100_000.0,
        annualization_periods: int = 252
    ) -> Dict[str, Any]:
        """
        Compute standard and advanced quantitative finance metrics using QuantStats and NumPy.
        """
        if daily_returns.empty or len(daily_returns) < 2:
            return {}

        # Basic returns
        total_return_pct = ((equity_series.iloc[-1] - initial_capital) / initial_capital) * 100.0
        bench_total_return_pct = float(
            (((1.0 + benchmark_returns).cumprod().iloc[-1] - 1.0) * 100.0)
            if not benchmark_returns.empty else 0.0
        )

        # QuantStats stats with safe fallbacks
        try:
            sharpe = float(qs.stats.sharpe(daily_returns, periods=annualization_periods))
            sharpe = round(sharpe, 2) if not np.isnan(sharpe) else 0.0
        except Exception:
            sharpe = 0.0

        try:
            sortino = float(qs.stats.sortino(daily_returns, periods=annualization_periods))
            sortino = round(sortino, 2) if not np.isnan(sortino) else 0.0
        except Exception:
            sortino = 0.0

        try:
            cagr = float(qs.stats.cagr(daily_returns, periods=annualization_periods)) * 100.0
            cagr = round(cagr, 2) if not np.isnan(cagr) else 0.0
        except Exception:
            cagr = 0.0

        try:
            max_dd = float(qs.stats.max_drawdown(daily_returns)) * 100.0
            max_dd = round(max_dd, 2) if not np.isnan(max_dd) else 0.0
        except Exception:
            max_dd = 0.0

        try:
            calmar = float(qs.stats.calmar(daily_returns, periods=annualization_periods))
            calmar = round(calmar, 2) if not np.isnan(calmar) else 0.0
        except Exception:
            calmar = 0.0

        try:
            volatility = float(qs.stats.volatility(daily_returns, periods=annualization_periods)) * 100.0
            volatility = round(volatility, 2) if not np.isnan(volatility) else 0.0
        except Exception:
            volatility = 0.0

        try:
            var_95 = float(qs.stats.var(daily_returns)) * 100.0
            var_95 = round(var_95, 2) if not np.isnan(var_95) else 0.0
        except Exception:
            var_95 = 0.0

        try:
            cvar_95 = float(qs.stats.cvar(daily_returns)) * 100.0
            cvar_95 = round(cvar_95, 2) if not np.isnan(cvar_95) else 0.0
        except Exception:
            cvar_95 = 0.0

        # Drawdown series
        peak = equity_series.cummax()
        drawdown_series = ((equity_series - peak) / peak) * 100.0

        # Trades stats
        closed_trades = [t for t in trades if t["type"] == "VENTE"]
        total_closed = len(closed_trades)
        winning_trades = [t for t in closed_trades if t["pnl"] > 0]
        losing_trades = [t for t in closed_trades if t["pnl"] < 0]

        win_rate = (len(winning_trades) / total_closed * 100.0) if total_closed > 0 else 0.0
        total_pnl = sum(t["pnl"] for t in closed_trades)
        gross_profits = sum(t["pnl"] for t in winning_trades)
        gross_losses = abs(sum(t["pnl"] for t in losing_trades))
        profit_factor = round(gross_profits / gross_losses, 2) if gross_losses > 0 else (99.0 if gross_profits > 0 else 0.0)

        # Monthly returns matrix
        monthly_table = PortfolioAnalytics._compute_monthly_returns(daily_returns)

        return {
            "initial_capital": initial_capital,
            "annualization_periods": annualization_periods,
            "final_equity": round(float(equity_series.iloc[-1]), 2),
            "total_return_pct": round(total_return_pct, 2),
            "benchmark_return_pct": round(bench_total_return_pct, 2),
            "cagr_pct": cagr,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "max_drawdown_pct": max_dd,
            "annualized_volatility_pct": volatility,
            "var_95_pct": var_95,
            "cvar_95_pct": cvar_95,
            "total_trades": len(trades),
            "closed_trades": total_closed,
            "winning_trades": len(winning_trades),
            "losing_trades": len(losing_trades),
            "win_rate_pct": round(win_rate, 1),
            "profit_factor": profit_factor,
            "total_pnl": round(total_pnl, 2),
            "monthly_returns": monthly_table,
            "drawdown_series": [round(float(v), 2) for v in drawdown_series]
        }

    @staticmethod
    def _compute_monthly_returns(daily_returns: pd.Series) -> Dict[str, Dict[str, float]]:
        """
        Produce a dictionary of {Year: {Jan: %, Feb: %, ..., YTD: %}}
        """
        try:
            m_returns = daily_returns.resample("ME").apply(lambda r: (1 + r).prod() - 1)
            months = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
            table = {}

            for dt, val in m_returns.items():
                year = str(dt.year)
                month_name = months[dt.month - 1]
                if year not in table:
                    table[year] = {m: 0.0 for m in months}
                    table[year]["YTD"] = 0.0

                table[year][month_name] = round(float(val) * 100.0, 2)

            # Calculate YTD for each year
            for year in table:
                y_returns = daily_returns.loc[str(year)]
                ytd = ((1 + y_returns).prod() - 1) * 100.0 if not y_returns.empty else 0.0
                table[year]["YTD"] = round(float(ytd), 2)

            return table
        except Exception as e:
            logger.warning(f"Could not compute monthly table: {e}")
            return {}

    @staticmethod
    def generate_quantstats_report(
        daily_returns: pd.Series,
        benchmark_returns: pd.Series,
        title: str = "Rapport de Performance QuantStats",
        reports_dir: Optional[str] = None
    ) -> Optional[str]:
        """
        Generate full HTML tear sheet via QuantStats and enhance with clean modern styling.
        """
        report_id = str(uuid.uuid4())[:8]
        target_dir = reports_dir or REPORTS_DIR
        os.makedirs(target_dir, exist_ok=True)
        report_path = os.path.join(target_dir, f"report_{report_id}.html")

        try:
            clean_returns = daily_returns.dropna().copy()
            clean_returns.name = "Strategy"

            clean_bench = benchmark_returns.dropna().reindex(clean_returns.index).fillna(0.0).copy()
            clean_bench.name = "Benchmark"

            from matplotlib import pyplot as plt
            with REPORT_PLOT_LOCK:
                try:
                    qs.reports.html(
                        returns=clean_returns,
                        benchmark=clean_bench if not clean_bench.empty else None,
                        output=report_path,
                        title=title,
                        download_filename=f"quantstats_{report_id}.html"
                    )
                finally:
                    plt.close("all")

            # Inject clean dark-mode responsive stylesheet into the generated HTML
            if os.path.exists(report_path):
                with open(report_path, "r", encoding="utf-8") as f:
                    content = f.read()

                dark_theme_css = """
                <style>
                    body {
                        background-color: #080c14 !important;
                        color: #e2e8f0 !important;
                        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
                        margin: 20px auto 140px auto !important;
                        padding: 0 20px 140px 20px !important;
                    }
                    .container {
                        max-width: 1150px !important;
                        margin: auto !important;
                        padding-bottom: 140px !important;
                    }
                    h1, h2, h3, h4, dt { color: #f8fafc !important; }
                    table {
                        background: #111827 !important;
                        color: #e2e8f0 !important;
                        border: 1px solid #1f293d !important;
                        border-radius: 12px !important;
                        box-shadow: 0 4px 15px rgba(0,0,0,0.3) !important;
                        margin-bottom: 45px !important;
                    }
                    thead th, thead td {
                        background: #1e293b !important;
                        color: #38bdf8 !important;
                        font-weight: 700 !important;
                    }
                    table td, table th {
                        border-color: #1e293b !important;
                        padding: 7px 12px !important;
                    }
                    table tr:hover { background: #1f293d !important; }
                    hr { border-color: #1f293d !important; margin: 35px 0 !important; }
                    #left, #right { float: none !important; width: 100% !important; margin: 25px 0 !important; }
                    svg {
                        background: #111827 !important;
                        border-radius: 12px !important;
                        padding: 15px 15px 35px 15px !important;
                        margin-bottom: 45px !important;
                        border: 1px solid #1f293d !important;
                        box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
                        overflow: visible !important;
                    }
                    svg text { fill: #94a3b8 !important; }
                    svg path.domain, svg line { stroke: #334155 !important; }
                    #monthly_heatmap, #eoy, #ddinfo {
                        margin-bottom: 60px !important;
                        padding-bottom: 50px !important;
                        overflow: visible !important;
                    }
                </style>
                """
                # The generated local report already has a URL. QuantStats may
                # leave a browser-only save() handler without its script.
                content = content.replace('<body onload="save()">', '<body>')
                content = content.replace("</head>", f"{dark_theme_css}</head>")
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(content)

            logger.info(f"Generated enhanced QuantStats HTML report at: {report_path}")
            return report_id

        except Exception as e:
            logger.error(f"Failed to generate QuantStats report: {e}")
            try:
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(f"""
                    <!DOCTYPE html>
                    <html>
                    <head><title>{escape(title)}</title><style>body{{font-family:sans-serif;padding:2rem;background:#0b0f19;color:#f8fafc;}}</style></head>
                    <body>
                        <h2>{escape(title)}</h2>
                        <p>Le rapport complet est indisponible pour cette série de {len(clean_returns)} rendements.</p>
                        <p>Les métriques calculées restent disponibles dans les résultats de la simulation.</p>
                    </body>
                    </html>
                    """)
                return report_id
            except Exception:
                return None
