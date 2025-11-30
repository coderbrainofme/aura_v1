import pandas as pd
import numpy as np
from pprint import pprint
from datetime import datetime, timezone
from decimal import Decimal

from aura.core.enums import Timeframe, Side, OrderStatus
from aura.core.types import TradeRecord
from aura.engines.brain_advisor import BrainAdvisor
from aura.research.strategy_zoo import StrategyZooManager
from aura.engines.prometheus import Prometheus, SovereignSignal
from aura.live.hephaestus import Hephaestus
import uuid

def run_hephaestus_test():
    """
    Tests the Hephaestus engine to ensure it can execute a SovereignSignal
    and return a TradeRecord.
    """
    print("--- Testing Hephaestus Engine ---")

    # 1. Instantiate BrainAdvisor and StrategyZooManager for Prometheus
    brain_advisor = BrainAdvisor()
    strategy_zoo_manager = StrategyZooManager()
    print("Instantiated BrainAdvisor and StrategyZooManager.")

    # 2. Instantiate Prometheus
    prometheus = Prometheus(brain_advisor, strategy_zoo_manager)
    print("Instantiated Prometheus.")

    # 3. Generate a sample SovereignSignal (requires minimal BrainAdvisor training)
    num_samples = 10
    synthetic_data = []
    for i in range(num_samples):
        numeric_features = {
            "pa.atr": np.random.rand() * 10,
            "ict.fvg_up_count": np.random.randint(0, 2),
            "regime.volatility": np.random.choice(["LOW", "MEDIUM", "HIGH"]),
            "news.minutes_to_next_event": np.random.rand() * 600,
        }
        cnn_embedding = np.random.rand(128)
        outcome = 1 if np.random.rand() > 0.4 else -1
        synthetic_data.append({
            "features_at_entry": numeric_features,
            "cnn_embedding_at_entry": cnn_embedding,
            "outcome": outcome
        })
    dataset_df = pd.DataFrame(synthetic_data)
    brain_advisor.train(dataset_df, epochs=1, batch_size=1)
    print("\nBrainAdvisor minimally trained for Prometheus test.")

    sample_timestamp = datetime.now(timezone.utc)
    sample_symbol = "XAUUSD"
    sample_timeframe = Timeframe.M15
    sample_features = {
        "pa.atr": 5.5,
        "ict.fvg_up_count": 1,
        "regime.volatility": "MEDIUM",
        "news.minutes_to_next_event": 120.0,
    }
    sample_cnn_embedding = np.random.rand(128)

    print("\nArchitecting signal with Prometheus...")
    # Force BrainAdvisor to give a BUY signal for testing Hephaestus
    # In a real scenario, this would come directly from brain_advisor.advise()
    forced_advice = {"p_win": 0.9, "action": "BUY"} 
    
    # Temporarily override Prometheus's internal call to brain_advisor.advise
    # This is a test-specific hack to ensure a signal is generated.
    original_advise_method = prometheus.brain_advisor.advise
    prometheus.brain_advisor.advise = lambda f, c: forced_advice

    signal = prometheus.architect_signal(
        timestamp=sample_timestamp,
        symbol=sample_symbol,
        timeframe=sample_timeframe,
        features=sample_features,
        cnn_embedding=sample_cnn_embedding
    )
    
    # Restore original method
    prometheus.brain_advisor.advise = original_advise_method

    if not signal:
        print("Prometheus advised HOLD, cannot test Hephaestus execution. (This should not happen with forced advice)")
        return

    # Ensure the signal has an entry_price for Hephaestus
    signal.entry_plan["entry_price"] = 2000.0 # Add a dummy entry price for testing

    # 4. Instantiate Hephaestus
    hephaestus = Hephaestus()

    # 5. Call execute_signal
    print(f"\nExecuting signal {signal.signal_id} with Hephaestus...")
    trade_record = hephaestus.execute_signal(signal)

    # 6. Verify the TradeRecord
    print("\n--- Generated TradeRecord ---")
    pprint(trade_record.dict())

    assert isinstance(trade_record, TradeRecord)
    assert trade_record.signal_id == uuid.UUID(signal.signal_id)
    assert trade_record.symbol == signal.symbol
    assert trade_record.side == signal.side
    assert trade_record.status == OrderStatus.OPEN
    assert trade_record.entry_price == Decimal("2000.0")
    print("\nVerification PASSED: TradeRecord generated successfully.")


if __name__ == "__main__":
    run_hephaestus_test()
