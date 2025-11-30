"""Thin wrapper around the CerberusGuard."""
from __future__ import annotations

from typing import List, Tuple

from aura.core.config import CerberusConfig, get_settings
from aura.core.types import Candle
from aura.data.cerberus import CerberusGuard
from aura.data.cerberus_validation import ValidationResult


class CerberusDataGuard:
    """Provide dependency-injected access to CerberusGuard."""

    def __init__(self, config: CerberusConfig | None = None):
        if config is None:
            config = get_settings().cerberus
        self.guard = CerberusGuard(config)

    def validate_candles(
        self,
        symbol: str,
        timeframe: str,
        candles: List[Candle],
        *,
        mode: str = "research",
    ) -> Tuple[List[Candle], ValidationResult]:
        """Validate candles and return cleaned list plus result."""
        return self.guard.validate(symbol, timeframe, candles, mode=mode)
