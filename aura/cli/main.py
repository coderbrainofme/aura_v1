"""Typer-based CLI for Aura backtests and reconciliation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import typer
import yaml

from aura.core.config import BacktestConfig, BacktestPhase
from aura.core.enums import Timeframe
from aura.data.ingest import load_ohlcv_csv
from aura.engines.alpha_factory import create_strategy
from aura.engines.alpha_factory.rules.rsi_mean_reversion import RsiMeanReversionStrategy
from aura.engines.alpha_miner import AlphaMinerEngine
from aura.engines.backtest_engine import BacktestEngine
from aura.engines.programmatic_decoders import ProgrammaticDecoderEngine
from aura.engines.brain_advisor import BrainAdvisor
from aura.core.results import backtest_result_to_dict, phase_result_to_dict
from aura.risk.guardian_config import GuardianConfig, default_guardian_config
from aura.risk.risk_config import RiskConfig, default_gold_risk_config
from aura.sim.phase_runner import PhaseRunner
from scripts.reconcile_day import run_reconciliation
from scripts.run_gold_brain_ab_experiment import run_ab_experiment
from scripts.run_gold_holdout_test import run_holdout
from scripts.print_gold_v1_profile import format_profile
from scripts.run_live_paper_gold import run_paper_session
from scripts.run_gold_paper_and_reconcile import run_paper_and_reconcile

app = typer.Typer(help="Aura v1 command line interface")


def _parse_datetime(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _parse_date(raw: str):
    return _parse_datetime(raw).date()


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise typer.BadParameter(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise typer.BadParameter("Config file must contain a mapping at the top level")
    return data


def _resolve_path(raw: str | None, base: Path) -> Path | None:
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = (base / candidate).resolve()
    return candidate


def _build_risk_config(node: Dict[str, Any] | None) -> RiskConfig:
    if not node:
        return default_gold_risk_config()
    return RiskConfig(**node)


def _build_guardian_config(node: Dict[str, Any] | None) -> GuardianConfig:
    if not node:
        return default_guardian_config()
    return GuardianConfig(**node)


def _build_brain_advisor(node: Dict[str, Any] | None, base: Path) -> BrainAdvisor | None:
    if not node or not node.get("enabled"):
        return None
    model_path = _resolve_path(node.get("model_path"), base)
    metadata_path = _resolve_path(node.get("metadata_path"), base)
    feature_names = node.get("feature_names")
    mode = node.get("mode", "off")
    try:
        return BrainAdvisor(
            model_path=str(model_path) if model_path else None,
            metadata_path=str(metadata_path) if metadata_path else None,
            feature_names=feature_names,
            mode=mode,
        )
    except Exception as exc:  # pragma: no cover - defensive
        typer.echo(f"[WARN] BrainAdvisor disabled: {exc}")
        return None


def _load_candles(symbol: str, timeframe: str) -> List:
    tf_enum = Timeframe(timeframe)
    path = Path("data") / "raw" / symbol / f"{tf_enum.value}.csv"
    if not path.exists():
        raise typer.BadParameter(f"Data file not found: {path}")
    return load_ohlcv_csv(path, symbol=symbol, timeframe=tf_enum)


def _build_backtest_config(data: Dict[str, Any]) -> BacktestConfig:
    try:
        symbol = data["symbol"].upper()
        timeframe = data["timeframe"]
        start = _parse_datetime(str(data["start"]))
        end = _parse_datetime(str(data["end"]))
    except KeyError as exc:
        raise typer.BadParameter(f"Missing required config field: {exc}") from exc

    phase_str = str(data.get("phase", "discovery")).lower()
    phase = BacktestPhase(phase_str)
    candles = _load_candles(symbol, timeframe)
    chaos_variants = int(data.get("chaos_variants", 0))
    seed = data.get("seed")
    return BacktestConfig(
        symbol=symbol,
        timeframe=timeframe,
        start=start,
        end=end,
        phase=phase,
        chaos_variants=chaos_variants,
        seed=seed,
        candles=candles,
    )


def _build_strategies(data: Dict[str, Any], symbol: str, timeframe: str) -> List:
    strategies_data = data.get("strategies")
    if not strategies_data:
        return [RsiMeanReversionStrategy(symbol=symbol, timeframe=timeframe)]
    strategies: List = []
    for strat_cfg in strategies_data:
        name = strat_cfg["name"]
        params = strat_cfg.get("params", {})
        params.setdefault("symbol", symbol)
        params.setdefault("timeframe", timeframe)
        strategies.append(create_strategy(name, **params))
    return strategies


def _summarize(result) -> str:
    trades = result.trades
    wins = [t for t in trades if t.pnl is not None and t.pnl > 0]
    losses = [t for t in trades if t.pnl is not None and t.pnl < 0]
    win_rate = (len(wins) / len(trades) * 100) if trades else 0.0
    total_pnl = sum(float(t.pnl or 0) for t in trades)
    return (
        f"Trades {len(trades)} | Wins {len(wins)} | Losses {len(losses)} | "
        f"Win% {win_rate:.2f} | MaxDD {result.max_drawdown_pct:.2f}% | PnL {total_pnl:.2f}"
    )


@app.command()
def backtest(config: str = typer.Option(..., "--config", help="YAML config path")) -> None:
    """Run a single BacktestConfig via BacktestEngine."""

    cfg_path = Path(config)
    data = _load_yaml(cfg_path)
    backtest_cfg = _build_backtest_config(data)
    risk_cfg = _build_risk_config(data.get("risk"))
    guardian_cfg = _build_guardian_config(data.get("guardian"))
    strategies = _build_strategies(data, backtest_cfg.symbol, backtest_cfg.timeframe)

    brain_cfg = data.get("brain")
    brain_advisor = _build_brain_advisor(brain_cfg, cfg_path.parent) if brain_cfg else None
    engine = BacktestEngine(
        alpha_miner=AlphaMinerEngine(),
        programmatic_decoders=ProgrammaticDecoderEngine(),
        brain_advisor=brain_advisor,
    )
    result = engine.run(backtest_cfg, strategies, risk_cfg, guardian_cfg)
    typer.echo("Backtest finished")
    typer.echo(_summarize(result))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path("logs") / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{backtest_cfg.symbol}_{backtest_cfg.timeframe}_{timestamp}.json"
    out_path.write_text(json.dumps(backtest_result_to_dict(result), indent=2))
    typer.echo(f"Saved detailed backtest result to {out_path}")


@app.command()
def phase(
    config: str = typer.Option(..., "--config", help="YAML config describing multiple runs"),
    phase: str = typer.Option(..., "--phase", help="discovery or clinical"),
) -> None:
    """Run PhaseRunner for a list of BacktestConfigs."""

    cfg_path = Path(config)
    data = _load_yaml(cfg_path)
    desired_phase = BacktestPhase(phase.lower())
    runs = data.get("runs") or data.get("configs")
    if not isinstance(runs, list) or not runs:
        raise typer.BadParameter("Config must contain a non-empty 'runs' list")

    configs: List[BacktestConfig] = []
    for run in runs:
        merged = {
            "symbol": run.get("symbol", data.get("symbol")),
            "timeframe": run.get("timeframe", data.get("timeframe")),
            "start": run.get("start"),
            "end": run.get("end"),
            "phase": desired_phase.value,
            "chaos_variants": run.get("chaos_variants", data.get("chaos_variants", 0)),
            "seed": run.get("seed", data.get("seed")),
        }
        configs.append(_build_backtest_config(merged))

    symbols = {cfg.symbol for cfg in configs}
    timeframes = {cfg.timeframe for cfg in configs}
    if len(symbols) != 1 or len(timeframes) != 1:
        raise typer.BadParameter("All runs must share the same symbol and timeframe for the default strategy")

    risk_cfg = _build_risk_config(data.get("risk"))
    guardian_cfg = _build_guardian_config(data.get("guardian"))
    brain_cfg = data.get("brain")
    brain_advisor = _build_brain_advisor(brain_cfg, cfg_path.parent) if brain_cfg else None
    engine = BacktestEngine(
        alpha_miner=AlphaMinerEngine(),
        programmatic_decoders=ProgrammaticDecoderEngine(),
        brain_advisor=brain_advisor,
    )
    runner = PhaseRunner(engine)
    strategy_list = _build_strategies(data, next(iter(symbols)), next(iter(timeframes)))

    if desired_phase == BacktestPhase.DISCOVERY:
        phase_result = runner.run_discovery(configs, strategy_list, risk_cfg, guardian_cfg)
    else:
        phase_result = runner.run_clinical(configs, strategy_list, risk_cfg, guardian_cfg)

    out_dir = Path("logs") / "phase_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    summary_path = out_dir / f"{desired_phase.value}_{timestamp}.yaml"
    payload = [
        {
            "config": {
                "symbol": res.config.symbol,
                "timeframe": res.config.timeframe,
                "start": res.config.start.isoformat(),
                "end": res.config.end.isoformat(),
            },
            "metrics": {
                "trades": len(res.trades),
                "max_dd_pct": res.max_drawdown_pct,
                "sharpe": res.sharpe,
                "sortino": res.sortino,
            },
        }
        for res in phase_result.results
    ]
    summary_path.write_text(yaml.safe_dump(payload))
    typer.echo(f"Phase run summary -> {summary_path}")
    full_path = out_dir / f"{desired_phase.value}_{timestamp}.json"
    full_path.write_text(json.dumps(phase_result_to_dict(phase_result), indent=2))
    typer.echo(f"Full PhaseResult saved to {full_path}")
    for res in phase_result.results:
        typer.echo(_summarize(res))


@app.command()
def reconcile_day(
    symbol: str = typer.Argument(...),
    timeframe: str = typer.Argument(...),
    date: str = typer.Argument(...),
    config: str = typer.Option(None, "--config", help="Optional reconcile config path"),
) -> None:
    """Replay a day and compare live vs backtest logs."""

    out_path = run_reconciliation(symbol.upper(), timeframe, date, config)
    typer.echo(f"Reconciliation report saved to {out_path}")


@app.command()
def gold_brain_ab_experiment(
    config_off: str = typer.Option(..., help="Brain OFF config path"),
    config_on: str = typer.Option(..., help="Brain ON config path"),
    out: str = typer.Option("reports/gold_brain_ab_experiment.json", help="Output JSON path"),
) -> None:
    payload = run_ab_experiment(Path(config_off), Path(config_on))
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    typer.echo(f"Gold Brain A/B report -> {out_path}")


@app.command()
def gold_profile(config: str = typer.Option("config/gold_v1_profile.yaml", help="Profile config path")) -> None:
    typer.echo(format_profile(Path(config)))


@app.command()
def gold_holdout(
    config: str = typer.Option("config/gold_v1_profile.yaml", help="Profile config path"),
    out: str = typer.Option("reports/gold_holdout_result.json", help="Output JSON path"),
) -> None:
    payload = run_holdout(Path(config))
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    typer.echo(f"Gold holdout metrics -> {out_path}")


@app.command()
def gold_live_paper(
    config: str = typer.Option("config/live_paper_gold.yaml", help="Live paper config path"),
    date: str = typer.Option(..., help="Trading date YYYY-MM-DD"),
    out: str = typer.Option(None, help="Optional JSON output path"),
) -> None:
    summary = run_paper_session(Path(config), _parse_date(date))
    typer.echo(json.dumps(summary, indent=2))
    if out:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))


@app.command()
def gold_paper_reconcile(
    live_config: str = typer.Option("config/live_paper_gold.yaml"),
    recon_config: str = typer.Option("config/reconcile_gold.yaml"),
    date: str = typer.Option(..., help="Trading date YYYY-MM-DD"),
    out: str = typer.Option("reports/gold_paper_reconcile.json", help="Output JSON path"),
) -> None:
    payload = run_paper_and_reconcile(Path(live_config), Path(recon_config), _parse_date(date), Path(out))
    typer.echo(json.dumps(payload, indent=2))
    typer.echo(f"Gold paper + reconciliation report -> {out}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
