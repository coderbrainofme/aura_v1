from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from .enums import (
    Timeframe,
    Side,
    OrderStatus,
    RegimeScope,
    RiskCode,
    SystemComponent,
    SystemEventType,
)


class DomainEvent(BaseModel):
    """
    Abstract base class for all events in the Aura ecosystem.

    - Immutable (event-sourced).
    - Has a unique id, a timestamp, a source tag, and an open context dict.
    """

    id: UUID = Field(default_factory=uuid4)
    time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = Field(description="The component or module that emitted the event.")
    context: Dict[str, Any] = Field(
        default_factory=dict,
        description="Flexible metadata for strategy- or event-specific details.",
    )

    model_config = ConfigDict(frozen=True)  # immutability


class Candle(BaseModel):
    """
    Immutable OHLCV bar.

    - Prices use Decimal for numeric fidelity.
    - time is the bar open time, timezone-aware UTC.
    """

    symbol: str
    timeframe: Timeframe
    time: datetime  # MUST be timezone-aware UTC
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: float

    model_config = ConfigDict(frozen=True)


class StrategyDescriptor(BaseModel):
    """
    Static definition / genealogy of a strategy family.

    This does not represent a single signal, but the "species":
    - family: high-level name (ICT_FVG_BREAKOUT)
    - specialist_id: which Specialist owns it (GOLD_SPECIALIST)
    """

    id: str = Field(alias="strategy_id")
    family: str = Field(description="Grouping label, e.g., 'ICT_FVG_BREAKOUT'.")
    specialist_id: str  # e.g. "GOLD_SPECIALIST"
    current_version: str = Field(description="Semantic version, e.g., '1.0.3'.")
    description: str
    labels: List[str] = Field(
        default_factory=list,
        description="Tags like 'trend-following', 'mean-reversion', etc.",
    )

    model_config = ConfigDict(frozen=True, populate_by_name=True)


class Signal(DomainEvent):
    """
    A trading recommendation produced by a strategy.

    This is a hypothesis: it proposes a trade, but does not guarantee execution.
    """

    source: str = "ORACLE"

    symbol: str
    bar_time: datetime  # candle context time (UTC)
    timeframe: Timeframe
    side: Side

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence in [0.0, 1.0].",
    )
    expected_rr: float = Field(
        gt=0.0,
        description="Expected risk/reward ratio for this setup.",
    )

    # Genealogy
    strategy_id: str
    strategy_version: str
    specialist_id: str
    run_id: str = Field(
        description="ID of the backtest or live run that produced this signal.",
    )


class TradeRecord(DomainEvent):
    """
    Immutable record of an actual trade lifecycle.

    - Links back to the originating Signal via signal_id.
    - Records prices as Decimal.
    """

    source: str = "EXECUTION"

    signal_id: UUID
    user_id: Optional[str] = None  # 'SIMULATOR' or a real user id

    symbol: str
    side: Side
    status: OrderStatus

    # Size & price
    size: float = Field(description="Position size in base units or lots.")
    entry_price: Decimal
    exit_price: Optional[Decimal] = None

    # PnL & costs (quote currency)
    pnl: Optional[Decimal] = None
    fee: Optional[Decimal] = None
    slippage_cost: Optional[Decimal] = None
    notional_entry: Optional[Decimal] = None
    notional_exit: Optional[Decimal] = None

    # Timing
    bar_time: datetime  # same as the Signal's bar_time
    entry_time: datetime
    exit_time: Optional[datetime] = None
    # Any broker/exchange metadata goes into `context` from DomainEvent


class ObservationEvent(DomainEvent):
    """
    Observation emitted by the Intra-Trade Monitor Engine for a live trade.
    """

    source: str = "INTRA_TRADE_MONITOR"

    trade_id: UUID
    symbol: str
    kind: str = Field(
        description="Observation kind, e.g. 'PATTERN_DETECTED', 'VOLATILITY_SPIKE'.",
    )


class RiskEvent(DomainEvent):
    """
    Risk-related event detected by the Guardian.
    """

    source: str = "GUARDIAN"

    user_id: str
    risk_code: RiskCode
    trade_id: Optional[UUID] = None
    signal_id: Optional[UUID] = None


class RegimeEvent(DomainEvent):
    """
    Market regime update emitted by the Janus Engine.
    """



    source: str = "JANUS_ENGINE"

    scope: RegimeScope
    symbol: Optional[str] = None
    asset_class: Optional[str] = None  # e.g. 'FX', 'CRYPTO', 'EQUITIES'
    regime_label: str  # e.g. "RISK_OFF", "LOW_VOLATILITY_CONTRACTION"
    regime_score: Optional[float] = None  # confidence or intensity


class MacroEconomicData(BaseModel):
    """
    Encapsulates various macro-economic indicators for the HeliosEngine.
    """
    timestamp: datetime = Field(description="Timestamp of the macro data, timezone-aware UTC.")
    gdp_growth_yoy: Optional[float] = Field(None, description="Year-over-year GDP growth rate.")
    cpi_yoy: Optional[float] = Field(None, description="Year-over-year Consumer Price Index (inflation) rate.")
    unemployment_rate: Optional[float] = Field(None, description="National unemployment rate.")
    interest_rate: Optional[float] = Field(None, description="Central bank's benchmark interest rate.")
    manufacturing_pmi: Optional[float] = Field(None, description="Purchasing Managers' Index for manufacturing.")
    services_pmi: Optional[float] = Field(None, description="Purchasing Managers' Index for services.")
    consumer_sentiment: Optional[float] = Field(None, description="Consumer sentiment index.")
    news_sentiment: Optional[float] = Field(None, description="Aggregated news sentiment score (e.g., -1.0 to 1.0).")


class SystemEvent(DomainEvent):
    """
    Internal system event (for Prometheus/Janus/Guardian/Atlas/etc).
    """

    source: str = "SYSTEM"

    component: SystemComponent
    event_type: SystemEventType


class TradeSnapshot(BaseModel):
    """
    Canonical, flat record for a single trade event, designed for ML datasets.
    This is the "DNA file" the Brain will train on.
    """
    # IDs
    trade_id: UUID = Field(default_factory=uuid4)
    pass_id: str = Field(description="Identifier for the backtest pass, e.g., 'pass_1_raw', 'pass_2_alpha'.")
    symbol: str
    timeframe: Timeframe
    timestamp: datetime = Field(description="Timestamp of the entry candle.")

    # CNN Features
    cnn_embedding: List[float]
    cnn_pattern_tag: str
    image_id: str

    # Decoder & News Features
    decoder_features: Dict[str, Any]
    news_features: Dict[str, Any]

    # Trade State (at entry)
    side: Side
    entry_price: float
    stop_loss: float
    target_price: float
    strategy_fired: str = Field(description="Name of the strategy that triggered the trade.")

    # Outcome
    outcome: int = Field(description="Win (1) or Loss (-1).")
    r_multiple: float = Field(description="Realized R-multiple of the trade.")
    mae_price: float = Field(description="Maximum Adverse Excursion in price terms.")
    mfe_price: float = Field(description="Maximum Favorable Excursion in price terms.")
    duration_bars: int = Field(description="Duration of the trade in bars.")
    exit_reason: str

    # Alpha-Mining Fields (for Pass 2)
    fix_type: Optional[str] = Field(None, description="e.g., 'filter', 'direction_change', 'risk_tweak', 'skip'.")
    fixed_side: Optional[Side] = None
    fixed_entry_price: Optional[float] = None
    fixed_stop_loss: Optional[float] = None
    fixed_target_price: Optional[float] = None
    fixed_outcome: Optional[int] = None
    fixed_r_multiple: Optional[float] = None
    
    model_config = ConfigDict(populate_by_name=True)


class AlphaMiningResult(BaseModel):
    """
    Represents a "fixed" trade scenario generated by the Alpha Mining Engine.
    """
    original_trade_id: UUID
    fix_description: str
    fixed_trade: TradeRecord
    fixed_outcome: int = Field(description="Win (1), Loss (-1), or Breakeven (0).")
    fixed_r_multiple: float


class MicroStrategy(BaseModel):
    """
    Represents a single micro-strategy derived from alpha mining.
    """
    id: UUID = Field(default_factory=uuid4)
    name: str
    conditions: Dict[str, Any] = Field(
        default_factory=dict,
        description="Conditions that trigger the strategy (e.g., {'RSI_over': 70})."
    )
    action: Side # e.g., LONG, SHORT, SKIP (if it's a filter)
    expected_r_multiple: float
    win_rate: Optional[float] = None
    source_fix_description: str = Field(
        description="Description of the alpha mining fix that generated this strategy."
    )
    regime_applicability: List[str] = Field(
        default_factory=list,
        description="List of market regimes where this strategy is applicable (e.g., ['RISK_ON', 'LOW_VOLATILITY'])."
    )
    labels: List[str] = Field(
        default_factory=list,
        description="Tags like 'trend-following', 'mean-reversion', 'scalping'."
    )


class NewsEvent(BaseModel):
    """
    Represents a single news or economic event.
    """
    id: UUID = Field(default_factory=uuid4)
    timestamp: datetime = Field(description="Timestamp of the news event, timezone-aware UTC.")
    headline: str
    sentiment: float = Field(ge=-1.0, le=1.0, description="Sentiment score (-1.0 to 1.0).")
    event_type: str = Field(description="Type of economic event (e.g., 'CPI', 'FOMC', 'NFP').")
    impact_level: str = Field(description="Impact level ('LOW', 'MEDIUM', 'HIGH').")
    symbol_impact: List[str] = Field(
        default_factory=list,
        description="List of symbols affected by this news (e.g., ['XAUUSD', 'EURUSD'])."
    )


class DataIssue(BaseModel):
    """
    Represents a data quality issue detected by the Cerberus Data Guard.
    """
    id: UUID = Field(default_factory=uuid4)
    timestamp: datetime = Field(description="Timestamp of the candle where the issue was detected.")
    issue_type: str = Field(description="Type of issue (e.g., 'MISSING_CANDLE', 'DUPLICATE_CANDLE').")
    description: str = Field(description="A detailed description of the issue.")
    severity: str = Field(description="Severity level ('LOW', 'MEDIUM', 'HIGH').")
