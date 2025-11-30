"""
This script demonstrates the usage of the NewsNLPEngine.

It instantiates the engine and queries for news features at various timestamps.
"""
from datetime import datetime, timedelta, timezone

from aura.engines.news_nlp import NewsNLPEngine


def run():
    """
    Demonstrates the functionality of the NewsNLPEngine.
    """
    print("--- Demonstrating NewsNLPEngine ---")

    # Instantiate the NewsNLPEngine
    news_engine = NewsNLPEngine()

    # Query for news features at various timestamps
    now = datetime.now(timezone.utc)

    # Timestamp 1: Close to a high-impact event
    timestamp1 = now - timedelta(days=5, hours=2)
    print(f"\nQuerying news features for timestamp: {timestamp1}")
    features1 = news_engine.get_news_features(timestamp1, symbol="XAUUSD")
    print(f"  Features: {features1}")

    # Timestamp 2: Close to a medium-impact event
    timestamp2 = now - timedelta(days=2, minutes=45)
    print(f"\nQuerying news features for timestamp: {timestamp2}")
    features2 = news_engine.get_news_features(timestamp2, symbol="XAUUSD")
    print(f"  Features: {features2}")

    # Timestamp 3: Far from any event
    timestamp3 = now - timedelta(days=10)
    print(f"\nQuerying news features for timestamp: {timestamp3}")
    features3 = news_engine.get_news_features(timestamp3)
    print(f"  Features: {features3}")

    # Timestamp 4: Close to a low-impact event, no specific symbol
    timestamp4 = now - timedelta(hours=1, minutes=10)
    print(f"\nQuerying news features for timestamp: {timestamp4}")
    features4 = news_engine.get_news_features(timestamp4)
    print(f"  Features: {features4}")

    print("\n--- NewsNLPEngine Demonstration Complete ---")


if __name__ == "__main__":
    run()
