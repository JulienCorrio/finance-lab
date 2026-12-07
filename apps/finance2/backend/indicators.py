"""
Module d'Indicateurs Techniques (bibliothèque ta et calculs vectorisés pandas).
Calcule plus de 30 indicateurs de Momentum, Tendance, Volatilité et Volume sur données OHLCV.
Fournit le registre des schémas et l'évaluation de conditions pour les stratégies et solveurs.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import ta

INDICATORS_CATALOG = {
    # ==================== MOMENTUM ====================
    "rsi": {
        "name": "RSI",
        "label": "Relative Strength Index (RSI)",
        "category": "Momentum",
        "description": "Vitesse et amplitude des variations de cours (0 à 100). Classiquement suracheté > 70, survendu < 30.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 2, "max": 100}],
        "outputs": [{"id": "rsi", "label": "Valeur RSI"}]
    },
    "stoch_rsi": {
        "name": "STOCHRSI",
        "label": "Stochastic RSI",
        "category": "Momentum",
        "description": "Oscillateur stochastique appliqué directement aux valeurs du RSI pour une réactivité accrue.",
        "params": [
            {"id": "period", "label": "Période RSI", "type": "int", "default": 14, "min": 3, "max": 50},
            {"id": "smooth1", "label": "Lissage 1", "type": "int", "default": 3, "min": 1, "max": 20},
            {"id": "smooth2", "label": "Lissage 2", "type": "int", "default": 3, "min": 1, "max": 20}
        ],
        "outputs": [
            {"id": "stochrsi", "label": "Valeur StochRSI"},
            {"id": "stochrsi_k", "label": "%K StochRSI"},
            {"id": "stochrsi_d", "label": "%D StochRSI"}
        ]
    },
    "macd": {
        "name": "MACD",
        "label": "MACD (Convergence Divergence)",
        "category": "Momentum",
        "description": "Différence entre deux moyennes exponentielles et sa ligne de signal.",
        "params": [
            {"id": "fast", "label": "Période Rapide", "type": "int", "default": 12, "min": 2, "max": 50},
            {"id": "slow", "label": "Période Lente", "type": "int", "default": 26, "min": 10, "max": 100},
            {"id": "signal", "label": "Période Signal", "type": "int", "default": 9, "min": 2, "max": 50}
        ],
        "outputs": [
            {"id": "macd", "label": "Ligne MACD"},
            {"id": "macd_signal", "label": "Ligne Signal"},
            {"id": "macd_diff", "label": "Histogramme MACD"}
        ]
    },
    "stoch": {
        "name": "STOCH",
        "label": "Stochastique (%K, %D)",
        "category": "Momentum",
        "description": "Position du cours de clôture dans le range haut/bas sur N périodes.",
        "params": [
            {"id": "k_period", "label": "Période %K", "type": "int", "default": 14, "min": 3, "max": 50},
            {"id": "d_period", "label": "Période %D", "type": "int", "default": 3, "min": 2, "max": 20}
        ],
        "outputs": [
            {"id": "stoch_k", "label": "Stochastique %K"},
            {"id": "stoch_d", "label": "Stochastique %D"}
        ]
    },
    "roc": {
        "name": "ROC",
        "label": "Rate of Change (ROC %)",
        "category": "Momentum",
        "description": "Variation relative du cours sur N périodes en pourcentage.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 12, "min": 1, "max": 252}],
        "outputs": [{"id": "roc", "label": "Valeur ROC (%)"}]
    },
    "williams_r": {
        "name": "WILLIAMS_R",
        "label": "Williams %R",
        "category": "Momentum",
        "description": "Oscillateur de momentum inversé borné de -100 à 0.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 3, "max": 50}],
        "outputs": [{"id": "williams_r", "label": "Williams %R"}]
    },
    "cci": {
        "name": "CCI",
        "label": "Commodity Channel Index",
        "category": "Momentum",
        "description": "Écart statistique du prix par rapport à sa moyenne mobile.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 20, "min": 5, "max": 100}],
        "outputs": [{"id": "cci", "label": "Valeur CCI"}]
    },
    "mfi": {
        "name": "MFI",
        "label": "Money Flow Index",
        "category": "Momentum",
        "description": "RSI pondéré par les volumes pour mesurer la pression acheteuse/vendeuse.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 3, "max": 60}],
        "outputs": [{"id": "mfi", "label": "Valeur MFI"}]
    },
    "tsi": {
        "name": "TSI",
        "label": "True Strength Index",
        "category": "Momentum",
        "description": "Double lissage exponentiel des variations de prix pour filtrer le bruit.",
        "params": [
            {"id": "slow", "label": "Période Lente", "type": "int", "default": 25, "min": 5, "max": 60},
            {"id": "fast", "label": "Période Rapide", "type": "int", "default": 13, "min": 2, "max": 30}
        ],
        "outputs": [{"id": "tsi", "label": "Valeur TSI"}]
    },
    "awesome": {
        "name": "AO",
        "label": "Awesome Oscillator (Bill Williams)",
        "category": "Momentum",
        "description": "Différence entre la SMA 5 et la SMA 34 calculée sur les points médians.",
        "params": [
            {"id": "fast", "label": "Période Rapide", "type": "int", "default": 5, "min": 2, "max": 20},
            {"id": "slow", "label": "Période Lente", "type": "int", "default": 34, "min": 10, "max": 60}
        ],
        "outputs": [{"id": "ao", "label": "Valeur AO"}]
    },
    "ultimate": {
        "name": "UO",
        "label": "Ultimate Oscillator (Larry Williams)",
        "category": "Momentum",
        "description": "Combine 3 horizons temporels (7, 14, 28) pour éliminer les faux signaux.",
        "params": [
            {"id": "w1", "label": "Période 1", "type": "int", "default": 7, "min": 2, "max": 20},
            {"id": "w2", "label": "Période 2", "type": "int", "default": 14, "min": 5, "max": 35},
            {"id": "w3", "label": "Période 3", "type": "int", "default": 28, "min": 10, "max": 60}
        ],
        "outputs": [{"id": "uo", "label": "Valeur Ultimate Oscillator"}]
    },
    "kama": {
        "name": "KAMA",
        "label": "Kaufman Adaptive Moving Average",
        "category": "Momentum",
        "description": "Moyenne mobile adaptative s'ajustant automatiquement à la volatilité et au bruit.",
        "params": [
            {"id": "period", "label": "Période", "type": "int", "default": 10, "min": 2, "max": 50},
            {"id": "fast", "label": "Période Rapide", "type": "int", "default": 2, "min": 1, "max": 10},
            {"id": "slow", "label": "Période Lente", "type": "int", "default": 30, "min": 10, "max": 60}
        ],
        "outputs": [{"id": "kama", "label": "Valeur KAMA"}]
    },
    "ppo": {
        "name": "PPO",
        "label": "Percentage Price Oscillator",
        "category": "Momentum",
        "description": "MACD normalisé en pourcentage (permet de comparer différents actifs).",
        "params": [
            {"id": "fast", "label": "Période Rapide", "type": "int", "default": 12, "min": 2, "max": 50},
            {"id": "slow", "label": "Période Lente", "type": "int", "default": 26, "min": 10, "max": 100},
            {"id": "signal", "label": "Signal", "type": "int", "default": 9, "min": 2, "max": 50}
        ],
        "outputs": [
            {"id": "ppo", "label": "Ligne PPO"},
            {"id": "ppo_signal", "label": "Signal PPO"},
            {"id": "ppo_hist", "label": "Histogramme PPO"}
        ]
    },

    # ==================== TENDANCE ====================
    "sma": {
        "name": "SMA",
        "label": "Moyenne Mobile Simple (SMA)",
        "category": "Tendance",
        "description": "Moyenne arithmétique simple des cours de clôture.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 50, "min": 2, "max": 300}],
        "outputs": [{"id": "sma", "label": "Valeur SMA"}]
    },
    "ema": {
        "name": "EMA",
        "label": "Moyenne Mobile Exponentielle (EMA)",
        "category": "Tendance",
        "description": "Moyenne mobile exponentielle accordant plus de poids aux cours récents.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 20, "min": 2, "max": 300}],
        "outputs": [{"id": "ema", "label": "Valeur EMA"}]
    },
    "wma": {
        "name": "WMA",
        "label": "Moyenne Mobile Pondérée (WMA)",
        "category": "Tendance",
        "description": "Moyenne attribuant une pondération linéaire décroissante.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 20, "min": 2, "max": 200}],
        "outputs": [{"id": "wma", "label": "Valeur WMA"}]
    },
    "adx": {
        "name": "ADX",
        "label": "Average Directional Index (ADX)",
        "category": "Tendance",
        "description": "Mesure la force d'une tendance (sans direction). Tendance confirmée si ADX > 25.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 5, "max": 50}],
        "outputs": [
            {"id": "adx", "label": "Valeur ADX"},
            {"id": "adx_pos", "label": "+DI Directionnel Positif"},
            {"id": "adx_neg", "label": "-DI Directionnel Négatif"}
        ]
    },
    "supertrend": {
        "name": "SUPERTREND",
        "label": "SuperTrend ATR",
        "category": "Tendance",
        "description": "Bande de tendance dynamique basée sur la volatilité ATR.",
        "params": [
            {"id": "period", "label": "Période ATR", "type": "int", "default": 10, "min": 3, "max": 50},
            {"id": "multiplier", "label": "Multiplicateur", "type": "float", "default": 3.0, "min": 1.0, "max": 6.0}
        ],
        "outputs": [{"id": "supertrend", "label": "Ligne SuperTrend"}]
    },
    "psar": {
        "name": "PSAR",
        "label": "Parabolic SAR (Stop and Reverse)",
        "category": "Tendance",
        "description": "Points d'inversion de tendance conçus par J. Welles Wilder.",
        "params": [
            {"id": "step", "label": "Facteur d'Accélération", "type": "float", "default": 0.02, "min": 0.01, "max": 0.1},
            {"id": "max_step", "label": "Accélération Max", "type": "float", "default": 0.2, "min": 0.1, "max": 0.5}
        ],
        "outputs": [{"id": "psar", "label": "Valeur Parabolic SAR"}]
    },
    "aroon": {
        "name": "AROON",
        "label": "Aroon Oscillator",
        "category": "Tendance",
        "description": "Détecte le début d'une nouvelle tendance et sa solidité.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 25, "min": 5, "max": 60}],
        "outputs": [
            {"id": "aroon_up", "label": "Aroon Up"},
            {"id": "aroon_down", "label": "Aroon Down"},
            {"id": "aroon_indicator", "label": "Oscillateur Aroon"}
        ]
    },
    "vortex": {
        "name": "VORTEX",
        "label": "Vortex Indicator (VI+, VI-)",
        "category": "Tendance",
        "description": "Mesure les flux directionnels ascendants et descendants.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 5, "max": 50}],
        "outputs": [
            {"id": "vortex_pos", "label": "VI+ Positif"},
            {"id": "vortex_neg", "label": "VI- Négatif"},
            {"id": "vortex_diff", "label": "VI Différence"}
        ]
    },
    "trix": {
        "name": "TRIX",
        "label": "TRIX Oscillator",
        "category": "Tendance",
        "description": "Taux de variation d'une moyenne mobile exponentielle lissée 3 fois.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 15, "min": 5, "max": 50}],
        "outputs": [{"id": "trix", "label": "Valeur TRIX"}]
    },
    "ichimoku": {
        "name": "ICHIMOKU",
        "label": "Ichimoku Kinko Hyo (Span A, Span B)",
        "category": "Tendance",
        "description": "Système de trading complet japonais (Tenkan, Kijun, Senkou Span A/B).",
        "params": [
            {"id": "conv", "label": "Conversion (Tenkan)", "type": "int", "default": 9, "min": 5, "max": 20},
            {"id": "base", "label": "Base (Kijun)", "type": "int", "default": 26, "min": 10, "max": 60},
            {"id": "span_b", "label": "Span B", "type": "int", "default": 52, "min": 20, "max": 120}
        ],
        "outputs": [
            {"id": "ichimoku_a", "label": "Senkou Span A"},
            {"id": "ichimoku_b", "label": "Senkou Span B"},
            {"id": "ichimoku_base", "label": "Kijun (Base)"},
            {"id": "ichimoku_conv", "label": "Tenkan (Conversion)"}
        ]
    },

    # ==================== VOLATILITÉ ====================
    "bbands": {
        "name": "BBANDS",
        "label": "Bandes de Bollinger (BB)",
        "category": "Volatilité",
        "description": "Enveloppe de volatilité calculée à partir d'une moyenne et d'écarts-types.",
        "params": [
            {"id": "period", "label": "Période", "type": "int", "default": 20, "min": 5, "max": 100},
            {"id": "std_dev", "label": "Écart-Type", "type": "float", "default": 2.0, "min": 0.5, "max": 4.0}
        ],
        "outputs": [
            {"id": "bb_high", "label": "Bande Supérieure"},
            {"id": "bb_mid", "label": "Bande Médiane"},
            {"id": "bb_low", "label": "Bande Inférieure"},
            {"id": "bb_pband", "label": "%B (Position relative 0..1)"},
            {"id": "bb_wband", "label": "Bandwidth (Largeur %)"}
        ]
    },
    "atr": {
        "name": "ATR",
        "label": "Average True Range (ATR)",
        "category": "Volatilité",
        "description": "Volatilité absolue moyenne en points ou dollars.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 2, "max": 50}],
        "outputs": [{"id": "atr", "label": "Valeur ATR"}]
    },
    "keltner": {
        "name": "KELTNER",
        "label": "Canaux de Keltner",
        "category": "Volatilité",
        "description": "Canaux basés sur une EMA centrale enveloppée de l'ATR.",
        "params": [
            {"id": "period", "label": "Période EMA", "type": "int", "default": 20, "min": 5, "max": 60},
            {"id": "atr_period", "label": "Période ATR", "type": "int", "default": 10, "min": 3, "max": 30}
        ],
        "outputs": [
            {"id": "kc_high", "label": "Canal Keltner Haut"},
            {"id": "kc_mid", "label": "Canal Keltner Médian"},
            {"id": "kc_low", "label": "Canal Keltner Bas"}
        ]
    },
    "donchian": {
        "name": "DONCHIAN",
        "label": "Canaux de Donchian (Breakout)",
        "category": "Volatilité",
        "description": "Plus haut et plus bas sur N périodes (Turtle Trading Strategy).",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 20, "min": 5, "max": 100}],
        "outputs": [
            {"id": "dc_high", "label": "Plus Haut N Périodes"},
            {"id": "dc_low", "label": "Plus Bas N Périodes"},
            {"id": "dc_mid", "label": "Médiane Donchian"}
        ]
    },
    "ulcer": {
        "name": "ULCER",
        "label": "Ulcer Index (Risque de Drawdown)",
        "category": "Volatilité",
        "description": "Mesure la profondeur et la durée des baisses sous le pic historique.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 5, "max": 50}],
        "outputs": [{"id": "ulcer", "label": "Valeur Ulcer Index"}]
    },

    # ==================== VOLUME ====================
    "obv": {
        "name": "OBV",
        "label": "On-Balance Volume (OBV)",
        "category": "Volume",
        "description": "Indicateur cumulatif associant le volume aux variations de prix.",
        "params": [],
        "outputs": [{"id": "obv", "label": "Valeur OBV"}]
    },
    "cmf": {
        "name": "CMF",
        "label": "Chaikin Money Flow (CMF)",
        "category": "Volume",
        "description": "Flux monétaire mesurant l'accumulation ou la distribution institutionnelle.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 20, "min": 5, "max": 50}],
        "outputs": [{"id": "cmf", "label": "Valeur CMF"}]
    },
    "force_index": {
        "name": "FORCE",
        "label": "Force Index (Alexander Elder)",
        "category": "Volume",
        "description": "Combine prix et volume pour quantifier la puissance des hausses et baisses.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 13, "min": 2, "max": 50}],
        "outputs": [{"id": "force_index", "label": "Force Index"}]
    },
    "eom": {
        "name": "EOM",
        "label": "Ease of Movement (EoM)",
        "category": "Volume",
        "description": "Facilité avec laquelle le cours progresse par rapport aux volumes engagés.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 3, "max": 50}],
        "outputs": [{"id": "eom", "label": "Valeur EoM"}]
    },
    "vwap": {
        "name": "VWAP",
        "label": "Volume Weighted Average Price (VWAP)",
        "category": "Volume",
        "description": "Prix moyen pondéré par les volumes sur la période considérée.",
        "params": [{"id": "period", "label": "Période", "type": "int", "default": 14, "min": 3, "max": 60}],
        "outputs": [{"id": "vwap", "label": "Valeur VWAP"}]
    }
}


class TechnicalAnalysisEngine:
    @staticmethod
    def get_catalog() -> Dict[str, Any]:
        return INDICATORS_CATALOG

    @staticmethod
    def compute_indicator(df: pd.DataFrame, indicator_key: str, params: Dict[str, Any]) -> pd.DataFrame:
        close = df["close"]
        high = df.get("high", close)
        low = df.get("low", close)
        volume = df.get("volume", pd.Series(1, index=df.index))

        result = pd.DataFrame(index=df.index)
        k = indicator_key.lower()

        # ==================== MOMENTUM ====================
        if k == "rsi":
            period = int(params.get("period", 14))
            result["rsi"] = ta.momentum.RSIIndicator(close=close, window=period).rsi()

        elif k == "stoch_rsi":
            period = int(params.get("period", 14))
            s1 = int(params.get("smooth1", 3))
            s2 = int(params.get("smooth2", 3))
            obj = ta.momentum.StochRSIIndicator(close=close, window=period, smooth1=s1, smooth2=s2)
            result["stochrsi"] = obj.stochrsi()
            result["stochrsi_k"] = obj.stochrsi_k()
            result["stochrsi_d"] = obj.stochrsi_d()

        elif k == "macd":
            fast = int(params.get("fast", 12))
            slow = int(params.get("slow", 26))
            sig = int(params.get("signal", 9))
            obj = ta.trend.MACD(close=close, window_fast=fast, window_slow=slow, window_sign=sig)
            result["macd"] = obj.macd()
            result["macd_signal"] = obj.macd_signal()
            result["macd_diff"] = obj.macd_diff()

        elif k == "stoch":
            kp = int(params.get("k_period", 14))
            dp = int(params.get("d_period", 3))
            obj = ta.momentum.StochasticOscillator(high=high, low=low, close=close, window=kp, smooth_window=dp)
            result["stoch_k"] = obj.stoch()
            result["stoch_d"] = obj.stoch_signal()

        elif k == "roc":
            period = int(params.get("period", 12))
            result["roc"] = ta.momentum.ROCIndicator(close=close, window=period).roc()

        elif k == "williams_r":
            period = int(params.get("period", 14))
            result["williams_r"] = ta.momentum.WilliamsRIndicator(high=high, low=low, close=close, lbp=period).williams_r()

        elif k == "cci":
            period = int(params.get("period", 20))
            result["cci"] = ta.trend.CCIIndicator(high=high, low=low, close=close, window=period).cci()

        elif k == "mfi":
            period = int(params.get("period", 14))
            result["mfi"] = ta.volume.MFIIndicator(high=high, low=low, close=close, volume=volume, window=period).money_flow_index()

        elif k == "tsi":
            slow = int(params.get("slow", 25))
            fast = int(params.get("fast", 13))
            result["tsi"] = ta.momentum.TSIIndicator(close=close, window_slow=slow, window_fast=fast).tsi()

        elif k == "awesome":
            fast = int(params.get("fast", 5))
            slow = int(params.get("slow", 34))
            result["ao"] = ta.momentum.AwesomeOscillatorIndicator(high=high, low=low, window1=fast, window2=slow).awesome_oscillator()

        elif k == "ultimate":
            w1 = int(params.get("w1", 7))
            w2 = int(params.get("w2", 14))
            w3 = int(params.get("w3", 28))
            result["uo"] = ta.momentum.UltimateOscillator(high=high, low=low, close=close, window1=w1, window2=w2, window3=w3).ultimate_oscillator()

        elif k == "kama":
            period = int(params.get("period", 10))
            fast = int(params.get("fast", 2))
            slow = int(params.get("slow", 30))
            result["kama"] = ta.momentum.KAMAIndicator(close=close, window=period, pow1=fast, pow2=slow).kama()

        elif k == "ppo":
            fast = int(params.get("fast", 12))
            slow = int(params.get("slow", 26))
            sig = int(params.get("signal", 9))
            obj = ta.momentum.PercentagePriceOscillator(close=close, window_fast=fast, window_slow=slow, window_sign=sig)
            result["ppo"] = obj.ppo()
            result["ppo_signal"] = obj.ppo_signal()
            result["ppo_hist"] = obj.ppo_hist()

        # ==================== TENDANCE ====================
        elif k == "sma":
            period = int(params.get("period", 50))
            result["sma"] = ta.trend.SMAIndicator(close=close, window=period).sma_indicator()

        elif k == "ema":
            period = int(params.get("period", 20))
            result["ema"] = ta.trend.EMAIndicator(close=close, window=period).ema_indicator()

        elif k == "wma":
            period = int(params.get("period", 20))
            result["wma"] = ta.trend.WMAIndicator(close=close, window=period).wma()

        elif k == "adx":
            period = int(params.get("period", 14))
            obj = ta.trend.ADXIndicator(high=high, low=low, close=close, window=period)
            result["adx"] = obj.adx()
            result["adx_pos"] = obj.adx_pos()
            result["adx_neg"] = obj.adx_neg()

        elif k == "supertrend":
            period = int(params.get("period", 10))
            mult = float(params.get("multiplier", 3.0))
            atr_s = ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=period).average_true_range()
            hl2 = (high + low) / 2.0
            lower_band = hl2 - (mult * atr_s)
            upper_band = hl2 + (mult * atr_s)
            st = pd.Series(index=df.index, dtype=float)
            st.loc[close >= hl2] = lower_band
            st.loc[close < hl2] = upper_band
            result["supertrend"] = st.ffill()

        elif k == "psar":
            step = float(params.get("step", 0.02))
            max_s = float(params.get("max_step", 0.2))
            result["psar"] = ta.trend.PSARIndicator(high=high, low=low, close=close, step=step, max_step=max_s).psar()

        elif k == "aroon":
            period = int(params.get("period", 25))
            obj = ta.trend.AroonIndicator(high=high, low=low, window=period)
            result["aroon_up"] = obj.aroon_up()
            result["aroon_down"] = obj.aroon_down()
            result["aroon_indicator"] = obj.aroon_indicator()

        elif k == "vortex":
            period = int(params.get("period", 14))
            obj = ta.trend.VortexIndicator(high=high, low=low, close=close, window=period)
            result["vortex_pos"] = obj.vortex_indicator_pos()
            result["vortex_neg"] = obj.vortex_indicator_neg()
            result["vortex_diff"] = obj.vortex_indicator_diff()

        elif k == "trix":
            period = int(params.get("period", 15))
            result["trix"] = ta.trend.TRIXIndicator(close=close, window=period).trix()

        elif k == "ichimoku":
            c_p = int(params.get("conv", 9))
            b_p = int(params.get("base", 26))
            s_p = int(params.get("span_b", 52))
            obj = ta.trend.IchimokuIndicator(high=high, low=low, window1=c_p, window2=b_p, window3=s_p)
            result["ichimoku_a"] = obj.ichimoku_a()
            result["ichimoku_b"] = obj.ichimoku_b()
            result["ichimoku_base"] = obj.ichimoku_base_line()
            result["ichimoku_conv"] = obj.ichimoku_conversion_line()

        # ==================== VOLATILITÉ ====================
        elif k == "bbands":
            period = int(params.get("period", 20))
            dev = float(params.get("std_dev", 2.0))
            obj = ta.volatility.BollingerBands(close=close, window=period, window_dev=dev)
            result["bb_high"] = obj.bollinger_hband()
            result["bb_mid"] = obj.bollinger_mavg()
            result["bb_low"] = obj.bollinger_lband()
            result["bb_pband"] = obj.bollinger_pband()
            result["bb_wband"] = obj.bollinger_wband()

        elif k == "atr":
            period = int(params.get("period", 14))
            result["atr"] = ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=period).average_true_range()

        elif k == "keltner":
            period = int(params.get("period", 20))
            atr_p = int(params.get("atr_period", 10))
            obj = ta.volatility.KeltnerChannel(high=high, low=low, close=close, window=period, window_atr=atr_p)
            result["kc_high"] = obj.keltner_channel_hband()
            result["kc_mid"] = obj.keltner_channel_mband()
            result["kc_low"] = obj.keltner_channel_lband()

        elif k == "donchian":
            period = int(params.get("period", 20))
            obj = ta.volatility.DonchianChannel(high=high, low=low, close=close, window=period)
            result["dc_high"] = obj.donchian_channel_hband()
            result["dc_mid"] = obj.donchian_channel_mband()
            result["dc_low"] = obj.donchian_channel_lband()

        elif k == "ulcer":
            period = int(params.get("period", 14))
            result["ulcer"] = ta.volatility.UlcerIndex(close=close, window=period).ulcer_index()

        # ==================== VOLUME ====================
        elif k == "obv":
            result["obv"] = ta.volume.OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()

        elif k == "cmf":
            period = int(params.get("period", 20))
            result["cmf"] = ta.volume.ChaikinMoneyFlowIndicator(high=high, low=low, close=close, volume=volume, window=period).chaikin_money_flow()

        elif k == "force_index":
            period = int(params.get("period", 13))
            result["force_index"] = ta.volume.ForceIndexIndicator(close=close, volume=volume, window=period).force_index()

        elif k == "eom":
            period = int(params.get("period", 14))
            result["eom"] = ta.volume.EaseOfMovementIndicator(high=high, low=low, volume=volume, window=period).ease_of_movement()

        elif k == "vwap":
            period = int(params.get("period", 14))
            result["vwap"] = ta.volume.VolumeWeightedAveragePrice(high=high, low=low, close=close, volume=volume, window=period).volume_weighted_average_price()

        return result
