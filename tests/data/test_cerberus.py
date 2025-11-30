from datetime import datetime, timedelta, timezone
from decimal import Decimal

from aura.core.types import Candle, Timeframe
from aura.data.cerberus import validate_and_clean


def _candle(ts: datetime, close: str) -> Candle:
    price = Decimal(close)
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.H1,
        time=ts,
        open=price,
        high=price + Decimal("1"),
        low=price - Decimal("1"),
        close=price,
        volume=1.0,
    )


def test_cerberus_flags_duplicates_and_outliers():
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    candles = [
        _candle(start, "100"),
        _candle(start, "101"),  # duplicate timestamp
        _candle(start + timedelta(hours=1), "300"),  # huge jump -> outlier
    ]

    cleaned, result = validate_and_clean(candles, symbol="XAUUSD", timeframe="1h")

    assert result.has_errors()
    assert result.quarantined
    assert len(cleaned) >= 1  # first candle survives
    issue_types = {issue.issue_type for issue in result.issues}
    assert "TEMPORAL_DUPLICATE" in issue_types
    assert "PRICE_OUTLIER" in issue_types
