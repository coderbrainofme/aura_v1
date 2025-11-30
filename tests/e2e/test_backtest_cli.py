from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from textwrap import dedent

from typer.testing import CliRunner

from aura.cli.main import app

runner = CliRunner()


def _write_sample_data(symbol: str) -> None:
    data_dir = Path("data") / "raw" / symbol
    data_dir.mkdir(parents=True, exist_ok=True)
    file_path = data_dir / "1m.csv"
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    lines = []
    for i in range(80):
        if i < 40:
            price = 2000 - i * 5
        else:
            price = 1800 + (i - 40) * 6
        ts = start + timedelta(minutes=i)
        line = f"{ts:%Y-%m-%d} {ts:%H:%M} {price:.2f} {price+1:.2f} {price-1:.2f} {price:.2f} 1000"
        lines.append(line)
    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_config(path: Path, symbol: str) -> None:
    content = dedent(
        f"""
        symbol: "{symbol}"
        timeframe: "1m"
        start: "2024-01-01T00:00:00Z"
        end: "2024-01-01T01:19:00Z"
        phase: "discovery"
        chaos_variants: 0
        risk:
          starting_equity: 10000
          risk_per_trade_pct: 0.5
          max_daily_drawdown_pct: 10
          max_open_positions: 3
          max_symbol_exposure_pct: 50
          max_total_exposure_pct: 100
          commission_per_trade: 1.0
          slippage_bps: 5
        guardian:
          max_intraday_drawdown_pct: 10
          max_strategy_drawdown_pct: 15
          max_consecutive_losses: 5
          cooling_off_minutes: 60
        """
    ).strip()
    path.write_text(content + "\n", encoding="utf-8")


def test_cli_backtest_runs(tmp_path) -> None:
    symbol = "CLITEST"
    _write_sample_data(symbol)
    cfg_path = tmp_path / "cli_backtest.yaml"
    _build_config(cfg_path, symbol)

    result = runner.invoke(app, ["backtest", "--config", str(cfg_path)])
    try:
        assert result.exit_code == 0, result.stdout
        assert "Backtest finished" in result.stdout
        assert "Trades" in result.stdout
    finally:
        data_dir = Path("data") / "raw" / symbol
        if data_dir.exists():
            for child in data_dir.glob("*"):
                child.unlink()
            data_dir.rmdir()
