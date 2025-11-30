"""
This script demonstrates the usage of the StrategyZooManager.

It creates dummy micro-strategies, adds them to the zoo, saves and loads the zoo,
and then retrieves strategies based on various criteria.
"""
from uuid import uuid4
from aura.core.types import MicroStrategy, Side
from aura.engines.strategy_zoo import StrategyZooManager


def run():
    """
    Demonstrates the functionality of the StrategyZooManager.
    """
    print("--- Demonstrating StrategyZooManager ---")

    # 1. Create some dummy MicroStrategy objects
    strategy1 = MicroStrategy(
        id=uuid4(),
        name="RSI Overbought Short",
        conditions={"RSI_over": 70, "volume_spike": True},
        action=Side.SHORT,
        expected_r_multiple=1.5,
        win_rate=0.6,
        source_fix_description="Flipped direction on RSI overbought",
        regime_applicability=["RISK_OFF", "HIGH_VOLATILITY"],
        labels=["mean-reversion", "scalping"],
    )

    strategy2 = MicroStrategy(
        id=uuid4(),
        name="Trend Following Long",
        conditions={"SMA_crossover": "bullish", "HTF_trend": "up"},
        action=Side.LONG,
        expected_r_multiple=2.0,
        win_rate=0.55,
        source_fix_description="Added HTF trend filter",
        regime_applicability=["RISK_ON", "LOW_VOLATILITY"],
        labels=["trend-following"],
    )

    strategy3 = MicroStrategy(
        id=uuid4(),
        name="FVG Skip in Range",
        conditions={"FVG_present": True, "market_regime": "RANGE"},
        action=Side.NONE, # Represents a skip
        expected_r_multiple=0.0, # No trade, so 0 R
        win_rate=0.0, # No trade
        source_fix_description="Skipped FVG trade in range market",
        regime_applicability=["NEUTRAL"],
        labels=["filter", "risk-management"],
    )

    # 2. Instantiate the StrategyZooManager
    zoo_manager = StrategyZooManager(storage_path="temp_strategy_zoo.json")

    # 3. Add the dummy strategies to the manager
    print("\nAdding strategies to the zoo...")
    zoo_manager.add_strategy(strategy1)
    zoo_manager.add_strategy(strategy2)
    zoo_manager.add_strategy(strategy3)
    print(f"Total strategies in zoo: {len(zoo_manager.strategies)}")

    # 4. Save the zoo to a file (already done by add_strategy)
    print("Strategies saved to temp_strategy_zoo.json")

    # 5. Load the zoo from the file (in a new instance of the manager)
    print("\nLoading strategies from file into a new manager instance...")
    new_zoo_manager = StrategyZooManager(storage_path="temp_strategy_zoo.json")
    print(f"Total strategies in new zoo instance: {len(new_zoo_manager.strategies)}")

    # 6. Retrieve strategies based on various criteria
    print("\nRetrieving strategies:")
    
    # Get all strategies
    all_strategies = new_zoo_manager.get_strategies()
    print(f"  All strategies ({len(all_strategies)}):")
    for s in all_strategies:
        print(f"    - {s.name} (ID: {s.id})")

    # Get strategies with 'trend-following' label
    trend_strategies = new_zoo_manager.get_strategies(labels=["trend-following"])
    print(f"\n  Strategies with 'trend-following' label ({len(trend_strategies)}):")
    for s in trend_strategies:
        print(f"    - {s.name}")

    # Get strategies for 'RISK_OFF' regime
    risk_off_strategies = new_zoo_manager.get_strategies(regimes=["RISK_OFF"])
    print(f"\n  Strategies for 'RISK_OFF' regime ({len(risk_off_strategies)}):")
    for s in risk_off_strategies:
        print(f"    - {s.name}")

    # Get LONG strategies
    long_strategies = new_zoo_manager.get_strategies(action=Side.LONG)
    print(f"\n  LONG strategies ({len(long_strategies)}):")
    for s in long_strategies:
        print(f"    - {s.name}")

    print("\n--- StrategyZooManager Demonstration Complete ---")


if __name__ == "__main__":
    run()
