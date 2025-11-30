"""PhaseRunner orchestrates Phase 1 discovery vs Phase 2 clinical runs."""
from __future__ import annotations

import random
from dataclasses import replace
from typing import List

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.results import PhaseResult
from aura.core.strategy import Strategy
from aura.engines.backtest_engine import BacktestEngine
from aura.risk.guardian_config import GuardianConfig
from aura.risk.risk_config import RiskConfig


class PhaseRunner:
    def __init__(self, engine: BacktestEngine):
        self.engine = engine

    def run_discovery(
        self,
        configs: List[BacktestConfig],
        strategies: List[Strategy],
        risk_config: RiskConfig,
        guardian_config: GuardianConfig,
    ) -> PhaseResult:
        results = []
        for config in configs:
            if config.phase != BacktestPhase.DISCOVERY:
                raise ValueError("Discovery runner received non-discovery config.")
            result = self.engine.run(config, strategies, risk_config, guardian_config)
            results.append(result)
        return PhaseResult(phase=BacktestPhase.DISCOVERY, results=results)

    def run_clinical(
        self,
        configs: List[BacktestConfig],
        strategies: List[Strategy],
        risk_config: RiskConfig,
        guardian_config: GuardianConfig,
    ) -> PhaseResult:
        results = []
        for config in configs:
            if config.phase != BacktestPhase.CLINICAL:
                raise ValueError("Clinical runner received non-clinical config.")
            variant_count = max(1, config.chaos_variants)
            seeds = self._variant_seeds(config, variant_count)
            for seed in seeds:
                variant_config = replace(config)
                result = self.engine.run(
                    variant_config,
                    strategies,
                    risk_config,
                    guardian_config,
                    chaos_seed=seed,
                )
                results.append(result)
        return PhaseResult(phase=BacktestPhase.CLINICAL, results=results)

    def _variant_seeds(self, config: BacktestConfig, count: int) -> List[int]:
        base_seed = config.seed if config.seed is not None else random.randint(0, 1_000_000)
        return [base_seed + idx for idx in range(count)]


__all__ = ["PhaseRunner"]
