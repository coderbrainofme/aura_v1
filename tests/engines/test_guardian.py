from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from aura.core.strategy import SovereignSignal
from aura.core.types import Timeframe
from aura.engines.guardian import GuardianEngine
from aura.risk.guardian_config import GuardianConfig, GuardianState
from aura.risk.portfolio import Portfolio


class DummyTrade:
    def __init__(self, pnl: float, ts: datetime, strategy_name: str | None = None):
        self.pnl = Decimal(str(pnl))
        self.exit_time = ts
        self.bar_time = ts
        self.symbol = "XAUUSD"
        self.context = {"strategy_name": strategy_name} if strategy_name else {}


def _make_portfolio(equity: float, peak: float) -> Portfolio:
    portfolio = Portfolio(
        cash=equity,
        equity=equity,
        open_positions={},
        closed_pnl=0.0,
        max_equity=peak,
    )
    portfolio.max_equity = peak
    return portfolio


def _signal(ts: datetime) -> SovereignSignal:
    return SovereignSignal(
        id="sig",
        symbol="XAUUSD",
        timeframe=Timeframe.M1.value,
        timestamp=ts,
        side="long",
        confidence=0.8,
        size_hint=1.0,
        reason="test",
    )


def test_guardian_transitions_to_halt_on_large_drawdown() -> None:
    config = GuardianConfig(
        max_intraday_drawdown_pct=5.0,
        max_strategy_drawdown_pct=6.0,
        max_consecutive_losses=3,
        cooling_off_minutes=60,
    )
    guardian = GuardianEngine(config, starting_equity=100_000.0)

    now = datetime(2024, 1, 1, tzinfo=timezone.utc)
    portfolio = _make_portfolio(equity=85_000.0, peak=100_000.0)
    trade = DummyTrade(-1_500.0, now)
    events = guardian.update_on_trade(portfolio, trade)
    assert guardian.state == GuardianState.HALT
    assert any(ev["state"] == GuardianState.HALT.value for ev in events)

    decision, _ = guardian.assess_signal(_signal(now), now, portfolio)
    assert decision.allow_entry is False
    assert decision.reason.startswith("halt")


def test_guardian_cooldown_moves_to_caution_then_normal() -> None:
    config = GuardianConfig(
        max_intraday_drawdown_pct=5.0,
        max_strategy_drawdown_pct=8.0,
        max_consecutive_losses=2,
        cooling_off_minutes=60,
    )
    guardian = GuardianEngine(config, starting_equity=100_000.0)
    now = datetime(2024, 1, 1, tzinfo=timezone.utc)

    # Force halt state
    portfolio = _make_portfolio(equity=96_000.0, peak=100_000.0)
    guardian.state = GuardianState.HALT
    guardian.last_halt_time = now - timedelta(minutes=31)

    decision, events = guardian.assess_signal(_signal(now), now, portfolio)
    assert decision.allow_entry is True
    assert decision.size_multiplier < 1.0
    assert guardian.state == GuardianState.CAUTION
    assert any(ev["state"] == GuardianState.CAUTION.value for ev in events)

    # Recover equity and ensure we go back to NORMAL
    recovered_portfolio = _make_portfolio(equity=99_000.0, peak=100_000.0)
    guardian.consecutive_losses = 0
    decision2, events2 = guardian.assess_signal(
        _signal(now + timedelta(minutes=1)),
        now + timedelta(minutes=1),
        recovered_portfolio,
    )
    assert guardian.state == GuardianState.NORMAL
    assert decision2.allow_entry is True
    assert decision2.size_multiplier == 1.0
    assert any(ev["state"] == GuardianState.NORMAL.value for ev in events2)


def test_guardian_disables_strategy_on_drawdown() -> None:
    config = GuardianConfig(
        max_intraday_drawdown_pct=5.0,
        max_strategy_drawdown_pct=5.0,
        max_consecutive_losses=3,
        cooling_off_minutes=60,
        per_strategy_cooling_minutes=30,
    )
    guardian = GuardianEngine(config, starting_equity=50_000.0)
    now = datetime(2024, 1, 1, tzinfo=timezone.utc)

    portfolio = _make_portfolio(equity=49_000.0, peak=50_000.0)
    trade = DummyTrade(-4_000.0, now, strategy_name="ict_liq")
    events = guardian.update_on_trade(portfolio, trade)
    assert any(ev.get("strategy_name") == "ict_liq" for ev in events)
    assert guardian.is_strategy_disabled("ict_liq")

    decision, veto_events = guardian.assess_signal(
        _signal(now + timedelta(minutes=1)),
        now + timedelta(minutes=1),
        portfolio,
        strategy_name="ict_liq",
    )
    assert decision.allow_entry is False
    assert any(ev.get("strategy_name") == "ict_liq" for ev in veto_events) or decision.reason.startswith("strategy")
