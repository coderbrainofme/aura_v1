"""
Engine 7: Macro/Regime Engine (Helios)

This engine is responsible for analyzing the broader market and macro-economic
context to classify the current "regime." This classification provides critical
context that other engines use to make decisions.

It is composed of two sub-engines:
1.  MarketRegimeEngine: Analyzes price action (volatility and trend).
2.  HeliosEngine: Analyzes fundamental macro-economic data to determine a
    higher-level regime (e.g., Risk-On, Risk-Off).
"""
from __future__ import annotations

from collections import deque
from enum import Enum
from typing import Any, Deque, Dict

from aura.core.types import Candle, MacroEconomicData
from aura.core.config import get_settings


class VolatilityRegime(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    UNKNOWN = "UNKNOWN"


class TrendRegime(str, Enum):
    UPTREND = "UPTREND"
    DOWNTREND = "DOWNTREND"
    RANGE = "RANGE"
    UNKNOWN = "UNKNOWN"


class MacroRegime(str, Enum):
    RISK_ON = "RISK_ON"
    RISK_OFF = "RISK_OFF"
    NEUTRAL = "NEUTRAL"
    UNKNOWN = "UNKNOWN"


class MarketRegimeEngine:
    """
    Analyzes volatility and trend to determine the current market regime
    based on price action data.
    """

    def __init__(self, atr_lookback: int = 50, trend_lookback: int = 20):
        self.atrs: Deque[float] = deque(maxlen=atr_lookback)
        self.closes: Deque[float] = deque(maxlen=trend_lookback)

    def update(self, candle: Candle, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Updates the engine with the latest features and returns the regime context.
        """
        # --- Update State ---
        current_atr = features.get("pa.atr")
        if current_atr is not None:
            self.atrs.append(current_atr)
        self.closes.append(float(candle.close))

        # --- Calculate Regimes ---
        vol_regime = self._get_volatility_regime()
        trend_regime = self._get_trend_regime()

        return {
            "market.regime.volatility": vol_regime,
            "market.regime.trend": trend_regime,
        }

    def _get_volatility_regime(self) -> VolatilityRegime:
        if len(self.atrs) < self.atrs.maxlen:
            return VolatilityRegime.UNKNOWN

        short_term_avg = sum(list(self.atrs)[-10:]) / 10
        long_term_avg = sum(self.atrs) / len(self.atrs)

        if long_term_avg == 0:
            return VolatilityRegime.UNKNOWN

        ratio = short_term_avg / long_term_avg
        if ratio > 1.5:
            return VolatilityRegime.HIGH
        if ratio < 0.75:
            return VolatilityRegime.LOW
        return VolatilityRegime.MEDIUM

    def _get_trend_regime(self) -> TrendRegime:
        if len(self.closes) < self.closes.maxlen:
            return TrendRegime.UNKNOWN

        short_term_ma = sum(list(self.closes)[-5:]) / 5
        long_term_ma = sum(self.closes) / len(self.closes)

        if short_term_ma > long_term_ma * 1.01:
            return TrendRegime.UPTREND
        if short_term_ma < long_term_ma * 0.99:
            return TrendRegime.DOWNTREND
        return TrendRegime.RANGE


class HeliosEngine:
    """
    The true Macro-Economic engine.

    Its purpose is to ingest fundamental data (e.g., news sentiment, interest
    rates, CPI data) to establish a high-level "macro regime."

    This is a placeholder implementation. Future versions will connect to
    real data sources.
    """

    def __init__(self):
        self.market_regime_engine = MarketRegimeEngine()
        # self.settings = get_settings().engines.helios_engine # TODO: Re-enable when settings are fully wired

    def get_macro_context(
        self,
        candle: Candle,
        features: Dict[str, Any],
        macro_data: Optional[MacroEconomicData] = None,
    ) -> Dict[str, Any]:
        """
        Determines the overall regime by combining market and macro context.
        """
        # 1. Get market regime from the sub-engine
        market_regime_context = self.market_regime_engine.update(candle, features)

        # 2. Determine macro regime
        # If no macro data is provided, we use a default "neutral" data object or mock
        if macro_data is None:
            macro_data = self._mock_macro_data(candle.time)
            
        macro_regime = self._get_macro_regime(macro_data)
        macro_context = {
            "macro.regime": macro_regime,
            "macro.news_sentiment": macro_data.news_sentiment,
            "macro.interest_rate": macro_data.interest_rate,
        }

        # 3. Combine and return all context
        combined_context = {**market_regime_context, **macro_context}
        return combined_context
    
    # Alias for backward compatibility or generic usage
    def update(self, candle: Candle, features: Dict[str, Any], macro_data: Optional[MacroEconomicData] = None) -> Dict[str, Any]:
        return self.get_macro_context(candle, features, macro_data)

    def _mock_macro_data(self, timestamp) -> MacroEconomicData:
        """Returns dummy macro data for testing/dev."""
        return MacroEconomicData(
            timestamp=timestamp,
            news_sentiment=0.0,
            interest_rate=0.05,
            gdp_growth_yoy=0.02,
            unemployment_rate=0.04
        )

    def _get_macro_regime(
        self, macro_data: MacroEconomicData
    ) -> MacroRegime:
        """
        Determines the macro regime based on hardcoded thresholds for now.
        """
        # Simple logic for v1
        if (macro_data.news_sentiment or 0) > 0.5 and (macro_data.interest_rate or 0) < 0.03:
            return MacroRegime.RISK_ON
        
        if (macro_data.news_sentiment or 0) < -0.5:
            return MacroRegime.RISK_OFF

        return MacroRegime.NEUTRAL
