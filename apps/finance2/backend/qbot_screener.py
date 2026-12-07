"""
Qbot InvesTool Market Screener Module.
Inspired by UFund-Me/Qbot (investool / qinvestool).
Performs real-time quantitative multi-factor screening across equities, ETFs, and cryptos.
Computes technical postures, Alpha scores, and recommendation signals.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional

from .data_manager import DataManager, DataUnavailableError

logger = logging.getLogger(__name__)


class QbotScreener:
    def __init__(self, data_manager: Optional[DataManager] = None):
        self.dm = data_manager or DataManager()

    def screen_universe(
        self,
        tickers: List[str],
        lookback_days: int = 365
    ) -> List[Dict[str, Any]]:
        """
        Screen a list of assets on technical indicators, momentum, volatility, and Qbot Alpha scores.
        """
        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=lookback_days + 60)).strftime("%Y-%m-%d")

        tickers = sorted(set(t.upper().strip() for t in tickers if t.strip()))
        universe_data = self.dm.fetch_universe_data(tickers, start_date, end_date)
        missing = sorted(set(tickers) - set(universe_data))
        if missing:
            raise DataUnavailableError(f"Ticker(s) introuvable(s) ou données indisponibles: {', '.join(missing)}.")

        results = []

        for ticker, df in universe_data.items():
            if df.empty or len(df) < 20:
                continue

            try:
                close = df["close"]
                high = df.get("high", close)
                low = df.get("low", close)
                volume = df.get("volume", pd.Series(1, index=df.index))

                curr_price = float(close.iloc[-1])
                prev_price = float(close.iloc[-2]) if len(close) > 1 else curr_price
                change_1d = ((curr_price - prev_price) / prev_price) * 100.0

                # Multi-horizon performance
                change_1m = float(((curr_price - close.iloc[-min(21, len(close))]) / close.iloc[-min(21, len(close))]) * 100.0)
                change_6m = float(((curr_price - close.iloc[-min(126, len(close))]) / close.iloc[-min(126, len(close))]) * 100.0)
                change_1y = float(((curr_price - close.iloc[0]) / close.iloc[0]) * 100.0)

                # Technical Indicators
                delta = close.diff()
                gain = float(delta.tail(14).clip(lower=0).mean())
                loss = float(-delta.tail(14).clip(upper=0).mean())
                activity = gain + loss
                rsi = 100.0 * gain / activity if np.isfinite(activity) and activity > 0 else 50.0

                # Moving averages
                sma_20 = float(close.rolling(20).mean().iloc[-1])
                sma_50 = float(close.rolling(min(50, len(close))).mean().iloc[-1])
                sma_200 = float(close.rolling(min(200, len(close))).mean().iloc[-1]) if len(close) >= 50 else sma_50
                dist_sma50 = ((curr_price - sma_50) / sma_50) * 100.0
                dist_sma200 = ((curr_price - sma_200) / sma_200) * 100.0

                # Volatility
                annualization_periods = self.dm.annualization_periods([ticker])
                roll_vol = float(close.pct_change().tail(21).std() * np.sqrt(annualization_periods) * 100.0)

                # Volume ratio
                avg_vol_20 = volume.tail(20).mean()
                curr_vol = volume.iloc[-1]
                vol_ratio = float(curr_vol / avg_vol_20) if avg_vol_20 > 0 else 1.0

                # Bollinger Bands %B
                std_20 = float(close.tail(20).std())
                bb_upper = sma_20 + (2.0 * std_20)
                bb_lower = sma_20 - (2.0 * std_20)
                bb_pband = float((curr_price - bb_lower) / (bb_upper - bb_lower)) if (bb_upper - bb_lower) > 0 else 0.5

                # Qbot Composite Alpha Score Calculation (0 to 100)
                # Combines Trend (> SMA50, > SMA200), Momentum (1M & 6M), Healthy RSI (40-65), Low Volatility bonus
                score = 50.0
                if curr_price > sma_50:
                    score += 12.0
                if curr_price > sma_200:
                    score += 12.0
                if change_1m > 0:
                    score += min(15.0, change_1m * 1.5)
                else:
                    score -= min(15.0, abs(change_1m) * 1.5)

                if 45 <= rsi <= 65:
                    score += 10.0  # Solid uptrend without overextension
                elif rsi < 30:
                    score += 8.0   # Oversold bounce opportunity
                elif rsi > 75:
                    score -= 8.0   # Extreme overbought caution

                if roll_vol < 25.0:
                    score += 8.0   # Low risk quality stability
                elif roll_vol > 55.0:
                    score -= 8.0   # High volatility penalty

                alpha_score = round(float(np.clip(score, 5.0, 98.0)), 1)

                # Signal & Posture
                if alpha_score >= 75.0:
                    signal = "ACHAT FORT"
                    signal_color = "emerald"
                elif alpha_score >= 60.0:
                    signal = "ACHAT"
                    signal_color = "sky"
                elif rsi < 32.0 and curr_price >= sma_200:
                    signal = "REBOND SURVENDU"
                    signal_color = "purple"
                elif alpha_score <= 35.0 or curr_price < sma_200 and rsi < 40:
                    signal = "VENTE FORTE"
                    signal_color = "rose"
                elif alpha_score <= 45.0:
                    signal = "VENTE"
                    signal_color = "orange"
                else:
                    signal = "NEUTRE"
                    signal_color = "gray"

                trend_status = "HAUSSIER" if curr_price > sma_50 > sma_200 else ("BAISSIER" if curr_price < sma_50 < sma_200 else "CONSOLIDATION")

                results.append({
                    "ticker": ticker,
                    "price": round(curr_price, 2),
                    "change_1d": round(change_1d, 2),
                    "change_1m": round(change_1m, 2),
                    "change_6m": round(change_6m, 2),
                    "change_1y": round(change_1y, 2),
                    "rsi": round(rsi, 1),
                    "volatility_ann": round(roll_vol, 1),
                    "bb_pband": round(bb_pband, 2),
                    "vol_ratio": round(vol_ratio, 2),
                    "dist_sma50": round(dist_sma50, 1),
                    "dist_sma200": round(dist_sma200, 1),
                    "trend_status": trend_status,
                    "alpha_score": alpha_score,
                    "signal": signal,
                    "signal_color": signal_color
                })

            except Exception as e:
                logger.warning(f"Error screening {ticker}: {e}")

        # Rank by Qbot Alpha Score descending
        results.sort(key=lambda x: x["alpha_score"], reverse=True)
        return results
