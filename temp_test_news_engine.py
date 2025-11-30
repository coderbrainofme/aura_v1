import pandas as pd
from pprint import pprint
from aura.engines.news_nlp import NewsNLPEngine

def run_news_engine_test():
    """
    Tests the NewsNLPEngine by checking the context generated for
    various timestamps.
    """
    print("--- Testing NewsNLPEngine ---")

    # 1. Instantiate the engine (will use its default sample events)
    news_engine = NewsNLPEngine()

    # 2. Define test timestamps
    test_timestamps = {
        "before_all": pd.to_datetime("2023-01-01 14:00:00").tz_localize('UTC'),
        "between_events": pd.to_datetime("2023-01-01 16:00:00").tz_localize('UTC'),
        "after_all": pd.to_datetime("2023-01-02 09:00:00").tz_localize('UTC'),
    }

    # 3. Get and verify context for each timestamp
    print("\n--- Verifying News Context ---")

    # Test case 1: Before all events
    ts1 = test_timestamps["before_all"]
    ctx1 = news_engine.get_context(ts1)
    print(f"\nContext for {ts1}:")
    pprint(ctx1)
    assert ctx1["news.minutes_to_next_event"] == 30.0
    assert ctx1["news.next_event_name"] == "US_CPI"
    assert ctx1["news.last_event_name"] is None
    print("Verification PASSED for 'before_all' case.")

    # Test case 2: Between two events
    ts2 = test_timestamps["between_events"]
    ctx2 = news_engine.get_context(ts2)
    print(f"\nContext for {ts2}:")
    pprint(ctx2)
    assert ctx2["news.minutes_to_next_event"] == 120.0
    assert ctx2["news.next_event_name"] == "FOMC_MINUTES"
    assert ctx2["news.minutes_from_last_event"] == 90.0
    assert ctx2["news.last_event_name"] == "US_CPI"
    print("Verification PASSED for 'between_events' case.")

    # Test case 3: After all events
    ts3 = test_timestamps["after_all"]
    ctx3 = news_engine.get_context(ts3)
    print(f"\nContext for {ts3}:")
    pprint(ctx3)
    assert ctx3["news.next_event_name"] is None
    assert ctx3["news.minutes_from_last_event"] == 60.0
    assert ctx3["news.last_event_name"] == "EU_PMI"
    print("Verification PASSED for 'after_all' case.")


if __name__ == "__main__":
    run_news_engine_test()
