"""GuardianEngine enforces drawdown and loss-streak guardrails."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from aura.risk.guardian_config import GuardianConfig, GuardianDecision, GuardianState

if TYPE_CHECKING:
    from aura.core.strategy import SovereignSignal
    from aura.core.types import TradeRecord
    from aura.risk.portfolio import Portfolio


@dataclass
class StrategyRiskState:
    """Tracks per-strategy equity and drawdown state."""

    equity: float
    max_equity: float
    consecutive_losses: int = 0
    state: GuardianState = GuardianState.NORMAL
    disabled_since: Optional[datetime] = None

    def drawdown_pct(self) -> float:
        if self.max_equity <= 0:
            return 0.0
        if self.equity >= self.max_equity:
            return 0.0
        return ((self.max_equity - self.equity) / self.max_equity) * 100.0


class GuardianEngine:
    """Tracks running risk state and approves or vetoes new entries."""

    def __init__(self, config: GuardianConfig, *, starting_equity: float = 10_000.0):
        self.config = config
        self.state: GuardianState = GuardianState.NORMAL
        self.consecutive_losses: int = 0
        self.last_halt_time: Optional[datetime] = None
        self.max_equity_seen: Optional[float] = starting_equity
        self.starting_equity = max(starting_equity, 1.0)
        self.strategy_states: Dict[str, StrategyRiskState] = {}

    def update_on_trade(self, portfolio: "Portfolio", trade: "TradeRecord") -> List[Dict[str, str]]:
        """Update state based on realized trade outcome and equity drawdown."""

        events: List[Dict[str, str]] = []
        pnl_value = float(trade.pnl) if trade.pnl is not None else 0.0
        if pnl_value < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        if self.max_equity_seen is None or portfolio.equity > self.max_equity_seen:
            self.max_equity_seen = portfolio.equity

        drawdown = portfolio.current_drawdown_pct()
        prev_state = self.state

        if drawdown >= self.config.max_strategy_drawdown_pct:
            self.state = GuardianState.HALT
            self.last_halt_time = (trade.exit_time or trade.bar_time or datetime.utcnow())
        elif (
            drawdown >= self.config.max_intraday_drawdown_pct
            or self.consecutive_losses >= self.config.max_consecutive_losses
        ):
            if self.state == GuardianState.NORMAL:
                self.state = GuardianState.CAUTION
        elif (
            self.state != GuardianState.NORMAL
            and drawdown < (self.config.max_intraday_drawdown_pct / 2)
            and self.consecutive_losses == 0
        ):
            self.state = GuardianState.NORMAL

        if self.state != prev_state:
            events.append(
                {
                    "time": (trade.exit_time or trade.bar_time or datetime.utcnow()).isoformat(),
                    "state": self.state.value,
                    "type": "state_change",
                    "reason": f"drawdown={drawdown:.2f}, losses={self.consecutive_losses}",
                }
            )

        strategy_name = self._extract_strategy_name(trade)
        if strategy_name:
            strat_event = self._update_strategy_state(strategy_name, pnl_value, trade)
            if strat_event:
                events.append(strat_event)

        return events

    def assess_signal(
        self,
        signal: "SovereignSignal",
        now: datetime,
        portfolio: "Portfolio",
        *,
        strategy_name: Optional[str] = None,
    ) -> Tuple[GuardianDecision, List[Dict[str, str]]]:
        """Return GuardianDecision for a pending signal plus optional state-change events."""

        drawdown = portfolio.current_drawdown_pct()
        events: List[Dict[str, str]] = []

        if self.state == GuardianState.HALT:
            if self.last_halt_time is None:
                self.last_halt_time = now
            cooldown = timedelta(minutes=self.config.cooling_off_minutes)
            cooldown_passed = now - self.last_halt_time >= cooldown
            recovered = drawdown < (self.config.max_strategy_drawdown_pct / 2)
            if cooldown_passed and recovered:
                self.state = GuardianState.CAUTION
                events.append(
                    {
                        "time": now.isoformat(),
                        "state": self.state.value,
                        "type": "state_change",
                        "reason": "cooldown elapsed; allowing cautious entries",
                    }
                )
            else:
                decision = GuardianDecision(
                    state=self.state,
                    size_multiplier=0.0,
                    allow_entry=False,
                    reason="halt active; awaiting cooldown or recovery",
                )
                return decision, events

        if self.state == GuardianState.CAUTION:
            if drawdown < (self.config.max_intraday_drawdown_pct / 2) and self.consecutive_losses == 0:
                self.state = GuardianState.NORMAL
                events.append(
                    {
                        "time": now.isoformat(),
                        "state": self.state.value,
                        "type": "state_change",
                        "reason": "drawdown recovered; resuming normal mode",
                    }
                )
            else:
                decision = GuardianDecision(
                    state=self.state,
                    size_multiplier=0.5,
                    allow_entry=True,
                    reason="caution mode due to drawdown/loss streak",
                )
                if strategy_name:
                    allow, strat_multiplier, strat_event, strat_reason = self._assess_strategy_gate(strategy_name, now)
                    if strat_event:
                        events.append(strat_event)
                    if not allow:
                        return (
                            GuardianDecision(
                                state=self.state,
                                size_multiplier=0.0,
                                allow_entry=False,
                                reason=strat_reason,
                            ),
                            events,
                        )
                    decision = GuardianDecision(
                        state=self.state,
                        size_multiplier=decision.size_multiplier * strat_multiplier,
                        allow_entry=True,
                        reason=strat_reason or decision.reason,
                    )
                return decision, events

        decision = GuardianDecision(
            state=self.state,
            size_multiplier=1.0,
            allow_entry=True,
            reason="normal mode",
        )

        if strategy_name:
            allow, strat_multiplier, strat_event, strat_reason = self._assess_strategy_gate(strategy_name, now)
            if strat_event:
                events.append(strat_event)
            if not allow:
                return (
                    GuardianDecision(
                        state=self.state,
                        size_multiplier=0.0,
                        allow_entry=False,
                        reason=strat_reason,
                    ),
                    events,
                )
            decision = GuardianDecision(
                state=self.state,
                size_multiplier=decision.size_multiplier * strat_multiplier,
                allow_entry=True,
                reason=strat_reason or decision.reason,
            )

        return decision, events

    # -- Helpers ---------------------------------------------------------------
    def _extract_strategy_name(self, trade: "TradeRecord") -> Optional[str]:
        context = getattr(trade, "context", None)
        if isinstance(context, dict):
            name = context.get("strategy_name")
            if isinstance(name, str):
                return name
        return None

    def _strategy_state(self, strategy_name: str) -> StrategyRiskState:
        if strategy_name not in self.strategy_states:
            self.strategy_states[strategy_name] = StrategyRiskState(
                equity=self.starting_equity,
                max_equity=self.starting_equity,
            )
        return self.strategy_states[strategy_name]

    def _update_strategy_state(
        self,
        strategy_name: str,
        pnl_value: float,
        trade: "TradeRecord",
    ) -> Optional[Dict[str, str]]:
        stats = self._strategy_state(strategy_name)
        stats.equity += pnl_value
        stats.max_equity = max(stats.max_equity, stats.equity)
        if pnl_value < 0:
            stats.consecutive_losses += 1
        else:
            stats.consecutive_losses = 0

        prev_state = stats.state
        drawdown = stats.drawdown_pct()

        if drawdown >= self.config.max_strategy_drawdown_pct:
            stats.state = GuardianState.HALT
            stats.disabled_since = trade.exit_time or trade.bar_time or datetime.utcnow()
        elif stats.state == GuardianState.NORMAL and stats.consecutive_losses >= self.config.max_consecutive_losses:
            stats.state = GuardianState.CAUTION
        elif (
            stats.state != GuardianState.NORMAL
            and drawdown < (self.config.max_strategy_drawdown_pct / 2)
            and stats.consecutive_losses == 0
        ):
            stats.state = GuardianState.NORMAL
            stats.disabled_since = None

        if stats.state != prev_state:
            return {
                "time": (trade.exit_time or trade.bar_time or datetime.utcnow()).isoformat(),
                "state": stats.state.value,
                "type": "state_change",
                "reason": f"strategy={strategy_name}, drawdown={drawdown:.2f}, losses={stats.consecutive_losses}",
                "strategy_name": strategy_name,
            }
        return None

    def _assess_strategy_gate(
        self,
        strategy_name: str,
        now: datetime,
    ) -> Tuple[bool, float, Optional[Dict[str, str]], str]:
        stats = self._strategy_state(strategy_name)
        cooldown_minutes = self.config.per_strategy_cooling_minutes or self.config.cooling_off_minutes
        cooldown = timedelta(minutes=cooldown_minutes)
        drawdown = stats.drawdown_pct()
        event: Optional[Dict[str, str]] = None

        if stats.state == GuardianState.HALT:
            disabled_since = stats.disabled_since or now
            if (now - disabled_since) >= cooldown and drawdown < (self.config.max_strategy_drawdown_pct / 2):
                stats.state = GuardianState.CAUTION
                event = {
                    "time": now.isoformat(),
                    "state": stats.state.value,
                    "type": "state_change",
                    "reason": f"strategy={strategy_name} cooldown elapsed",
                    "strategy_name": strategy_name,
                }
            else:
                reason = f"strategy '{strategy_name}' halted"
                return False, 0.0, event, reason

        if stats.state == GuardianState.CAUTION:
            if drawdown < (self.config.max_strategy_drawdown_pct / 2) and stats.consecutive_losses == 0:
                stats.state = GuardianState.NORMAL
                stats.disabled_since = None
                event = {
                    "time": now.isoformat(),
                    "state": stats.state.value,
                    "type": "state_change",
                    "reason": f"strategy={strategy_name} recovered; resuming normal",
                    "strategy_name": strategy_name,
                }
                return True, 1.0, event, f"strategy '{strategy_name}' recovered"
            return True, 0.5, event, f"strategy '{strategy_name}' in caution"

        return True, 1.0, event, "normal mode"

    def is_strategy_disabled(self, strategy_name: str) -> bool:
        """Helper for tests; True if strategy is halted."""
        stats = self._strategy_state(strategy_name)
        return stats.state == GuardianState.HALT
