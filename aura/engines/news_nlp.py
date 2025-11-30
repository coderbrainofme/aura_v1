"""
Engine 6: News/NLP Engine

This engine is responsible for processing news and event data to generate
features that can be used in backtesting.
"""
from __future__ import annotations

from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta, timezone
from uuid import UUID

from aura.core.types import NewsEvent


class NewsNLPEngine:
    """
    Provides news-related features for a given timestamp.
    """

    def __init__(self, historical_news: Optional[List[NewsEvent]] = None):
        self.historical_news = historical_news if historical_news is not None else self._load_dummy_news()

    def _load_dummy_news(self) -> List[NewsEvent]:
        """
        Loads a dummy set of historical news events for demonstration.
        In a real scenario, this would load from a database or API.
        """
        now = datetime.now(timezone.utc)
        return [
            NewsEvent(
                id=UUID("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"),
                timestamp=now - timedelta(days=5, hours=3),
                headline="Major central bank hints at rate hike",
                sentiment=-0.7,
                event_type="INTEREST_RATE_DECISION",
                impact_level="HIGH",
                symbol_impact=["XAUUSD", "EURUSD"],
            ),
            NewsEvent(
                id=UUID("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a12"),
                timestamp=now - timedelta(days=2, minutes=30),
                headline="CPI data comes in lower than expected",
                sentiment=0.6,
                event_type="CPI_RELEASE",
                impact_level="MEDIUM",
                symbol_impact=["XAUUSD"],
            ),
            NewsEvent(
                id=UUID("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a13"),
                timestamp=now - timedelta(hours=1),
                headline="Minor geopolitical tensions ease",
                sentiment=0.2,
                event_type="GEOPOLITICAL",
                impact_level="LOW",
                symbol_impact=[],
            ),
        ]

    def get_news_features(self, timestamp: datetime, symbol: Optional[str] = None) -> Dict[str, Any]:
        """
        Returns relevant news features for a given timestamp and optional symbol.
        """
        relevant_news: List[NewsEvent] = []
        for news_event in self.historical_news:
            # Consider news events within a certain window (e.g., +/- 24 hours)
            if abs((news_event.timestamp - timestamp).total_seconds()) < timedelta(days=1).total_seconds():
                if symbol is None or not news_event.symbol_impact or symbol in news_event.symbol_impact:
                    relevant_news.append(news_event)

        if not relevant_news:
            return {
                "news.sentiment_avg": 0.0,
                "news.high_impact_event_nearby": False,
                "news.event_count": 0,
            }

        # Aggregate sentiment
        avg_sentiment = sum(event.sentiment for event in relevant_news) / len(relevant_news)

        # Check for high impact events
        high_impact_event_nearby = any(event.impact_level == "HIGH" for event in relevant_news)

        return {
            "news.sentiment_avg": avg_sentiment,
            "news.high_impact_event_nearby": high_impact_event_nearby,
            "news.event_count": len(relevant_news),
            # Add more aggregated features as needed
        }