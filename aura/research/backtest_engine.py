"""
Compatibility shim that re-exports the unified BacktestEngine.

The original research BacktestEngine diverged from the engines version.
We now use a single implementation in aura.engines.backtest_engine.
"""

from aura.engines.backtest_engine import BacktestEngine

__all__ = ["BacktestEngine"]
