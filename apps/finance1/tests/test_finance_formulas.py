from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from data_pipeline import normalize_currency_code
from technical_signals import add_indicators, signal_backtest
from valuation_models import (
    altman_z_score,
    beneish_m_score,
    dcf_valuation,
    dupont_five_factor,
    reverse_dcf_growth,
)


class FinanceFormulaTests(unittest.TestCase):
    def test_dcf_known_value_and_terminal_value_share(self) -> None:
        result = dcf_valuation(
            base_cash_flow=100,
            growth_rates=[0.05],
            discount_rate=0.10,
            terminal_growth=0.02,
            shares=10,
            cash=20,
            debt=10,
            method="FCFF",
        )
        first_flow = 105.0
        terminal_value = first_flow * 1.02 / (0.10 - 0.02)
        pv_explicit = first_flow / (1.10**0.5)
        pv_terminal = terminal_value / (1.10**0.5)
        self.assertAlmostEqual(result.projected_cash_flows[0], first_flow)
        self.assertAlmostEqual(result.present_value_explicit, pv_explicit)
        self.assertAlmostEqual(result.present_value_terminal, pv_terminal)
        self.assertAlmostEqual(result.fair_value_per_share, (pv_explicit + pv_terminal + 10) / 10)
        self.assertAlmostEqual(result.terminal_value_share, pv_terminal / (pv_explicit + pv_terminal))

    def test_dcf_rebases_old_cash_flow_to_valuation_date(self) -> None:
        current = dcf_valuation(100, [0.05], 0.10, 0.02, 10, 20, 10, "FCFF")
        aged = dcf_valuation(100, [0.05], 0.10, 0.02, 10, 20, 10, "FCFF", base_age_years=0.5)
        self.assertAlmostEqual(aged.projected_cash_flows[0], 100 * 1.05**1.5)
        self.assertGreater(aged.fair_value_per_share, current.fair_value_per_share)

    def test_reverse_dcf_recovers_known_growth(self) -> None:
        expected_growth = 0.05
        result = dcf_valuation(100, [expected_growth] * 5, 0.10, 0.02, 10, 20, 10, "FCFF")
        implied = reverse_dcf_growth(
            result.fair_value_per_share, 100, 0.10, 0.02, 5, 10, 20, 10, "FCFF"
        )
        self.assertAlmostEqual(implied, expected_growth, places=7)

    def test_altman_known_value(self) -> None:
        score = altman_z_score(100, 50, 20, 200, 100, 300, 200)
        self.assertAlmostEqual(score, 3.98)

    def test_dupont_five_factor_known_value(self) -> None:
        result = dupont_five_factor(10, 12, 15, 100, 80, 40)
        self.assertAlmostEqual(result["charge_fiscale"], 10 / 12)
        self.assertAlmostEqual(result["charge_interets"], 12 / 15)
        self.assertAlmostEqual(result["roe"], 0.25)

    def test_beneish_known_value(self) -> None:
        values = {name: 1.0 for name in ("dsri", "gmi", "aqi", "sgi", "depi", "sgai", "tata", "lvgi")}
        expected = -4.84 + 0.920 + 0.528 + 0.404 + 0.892 + 0.115 - 0.172 + 4.679 - 0.327
        self.assertAlmostEqual(beneish_m_score(values), expected)

    def test_minor_currency_units_are_detected_before_uppercasing(self) -> None:
        self.assertEqual(normalize_currency_code("GBp"), ("GBP", 0.01))
        self.assertEqual(normalize_currency_code("GBX"), ("GBP", 0.01))
        self.assertEqual(normalize_currency_code("ZAc"), ("ZAR", 0.01))
        self.assertEqual(normalize_currency_code("ILA"), ("ILS", 0.01))
        self.assertEqual(normalize_currency_code("GBP"), ("GBP", 1.0))

    def test_volume_average_is_an_average_of_volume(self) -> None:
        index = pd.date_range("2025-01-01", periods=80, freq="B")
        close = np.linspace(10, 30, len(index))
        volume = np.arange(1000, 1000 + len(index), dtype=float)
        prices = pd.DataFrame(
            {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": volume},
            index=index,
        )
        result = add_indicators(prices)
        self.assertAlmostEqual(result["vma20"].iloc[-1], np.mean(volume[-20:]))
        self.assertNotAlmostEqual(result["vma20"].iloc[-1], result["vwap"].iloc[-1])

    def test_neutral_confluence_is_reachable(self) -> None:
        index = pd.date_range("2025-01-01", periods=100, freq="B")
        close = np.linspace(10, 20, len(index))
        prices = pd.DataFrame(
            {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1000.0},
            index=index,
        )
        result = add_indicators(prices)
        self.assertEqual(result["signal"].iloc[-1], "Neutre")
        self.assertEqual(result["signal_score"].iloc[-1], 2)

    def test_backtest_uses_non_overlapping_trades_and_holdout(self) -> None:
        index = pd.date_range("2025-01-01", periods=100, freq="B")
        close = 100 * (1.01 ** np.arange(100))
        frame = pd.DataFrame({"close": close, "signal_score": 3.0}, index=index)
        result = signal_backtest(frame, horizon=10, fee_bps=10, validation_fraction=0.30)
        self.assertEqual(result.loc[("Confluence haussière", "Période ancienne"), "Occurrences"], 6)
        self.assertEqual(result.loc[("Confluence haussière", "Hors-échantillon"), "Occurrences"], 2)
        self.assertAlmostEqual(
            result.loc[("Confluence haussière", "Hors-échantillon"), "Rendement moyen directionnel"],
            1.01**10 - 1 - 0.001,
        )
        self.assertTrue(np.isnan(result.loc[("Confluence haussière", "Hors-échantillon"), "p-value"]))

    def test_short_borrow_cost_is_applied_to_bearish_signals(self) -> None:
        index = pd.date_range("2025-01-01", periods=100, freq="B")
        frame = pd.DataFrame({"close": 100.0, "signal_score": 0.0}, index=index)
        result = signal_backtest(
            frame,
            horizon=5,
            fee_bps=0,
            validation_fraction=0.30,
            annual_short_borrow_rate=0.252,
        )
        self.assertAlmostEqual(
            result.loc[("Confluence baissière", "Hors-échantillon"), "Rendement moyen directionnel"],
            -0.252 * 5 / 252,
        )


if __name__ == "__main__":
    unittest.main()
