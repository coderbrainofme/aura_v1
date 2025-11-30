from aura.risk.portfolio import Portfolio
from aura.risk.risk_config import RiskConfig


def test_portfolio_open_close_and_drawdown() -> None:
    risk_config = RiskConfig(
        starting_equity=100_000.0,
        risk_per_trade_pct=0.5,
        max_daily_drawdown_pct=5.0,
        max_open_positions=2,
        max_symbol_exposure_pct=100.0,
        max_total_exposure_pct=200.0,
        commission_per_trade=3.0,
        slippage_bps=1.5,
    )
    portfolio = Portfolio(
        cash=risk_config.starting_equity,
        equity=risk_config.starting_equity,
        open_positions={},
        closed_pnl=0.0,
        max_equity=risk_config.starting_equity,
    )
    assert portfolio.equity == 100_000.0

    assert portfolio.can_open("XAUUSD", 50_000, risk_config)
    portfolio.open_position("XAUUSD", "long", size=1.0, entry_price=1_000.0)

    portfolio.mark_to_market({"XAUUSD": 1_010.0})
    assert portfolio.equity > portfolio.cash

    pnl = portfolio.close_position("XAUUSD", 990.0, risk_config)
    assert pnl < 0

    portfolio.mark_to_market({"XAUUSD": 990.0})
    drawdown = portfolio.current_drawdown_pct()
    assert drawdown > 0
