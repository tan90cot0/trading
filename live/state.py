"""Paper-trading state: cash, positions, trade log, equity curve.

Persisted as JSON in data/paper/state.json. Loaded fresh on every run so the
daily cycle is stateless from the runner's perspective.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from config import PROJECT_ROOT

STATE_DIR = PROJECT_ROOT / "data" / "paper"
STATE_FILE = STATE_DIR / "state.json"


@dataclass
class PaperTrade:
    timestamp: str         # ISO8601
    symbol: str
    shares: float          # signed: + buy, - sell
    price: float
    fee: float
    notional: float
    note: str = ""


@dataclass
class PaperState:
    cash: float
    positions: dict[str, float] = field(default_factory=dict)
    trades: list[PaperTrade] = field(default_factory=list)
    equity_curve: list[tuple[str, float]] = field(default_factory=list)  # (date, equity)
    last_rebalance: str | None = None
    strategy_name: str = ""
    initial_capital: float = 0.0
    created_at: str = ""
    # Cross-run strategy state. Needed so signal-event strategies can compare
    # today's picks to yesterday's without re-instantiating fresh state on every
    # daily-cycle run.
    strategy_last_picks: list[str] = field(default_factory=list)
    strategy_last_pick_date: str | None = None

    @classmethod
    def fresh(cls, initial_capital: float, strategy_name: str) -> "PaperState":
        return cls(
            cash=initial_capital,
            initial_capital=initial_capital,
            strategy_name=strategy_name,
            created_at=datetime.utcnow().isoformat(),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["trades"] = [asdict(t) if not isinstance(t, dict) else t for t in self.trades]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PaperState":
        d = dict(d)
        d["trades"] = [PaperTrade(**t) for t in d.get("trades", [])]
        return cls(**d)


def save(state: PaperState, path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=2, default=str))
    tmp.replace(path)


def load(path: Path = STATE_FILE) -> PaperState | None:
    if not path.exists():
        return None
    return PaperState.from_dict(json.loads(path.read_text()))


def initialize_if_missing(
    initial_capital: float,
    strategy_name: str,
    path: Path = STATE_FILE,
) -> PaperState:
    existing = load(path)
    if existing is not None:
        return existing
    fresh = PaperState.fresh(initial_capital, strategy_name)
    save(fresh, path)
    return fresh
