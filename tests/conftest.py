from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llmbl.cli import _llm, _setup  # noqa: E402
from llmbl.data.synthetic import generate  # noqa: E402
from llmbl.pipeline import Pipeline  # noqa: E402


@pytest.fixture(scope="session")
def ws(tmp_path_factory):
    """A small synthetic workspace shared by the end-to-end tests."""
    path = tmp_path_factory.mktemp("ws")
    info = generate(path, seed=11, years=4, signal_strength=1.0)
    return path, info


@pytest.fixture(scope="session")
def env(ws):
    path, info = ws
    s, ips, universe, store = _setup(str(path / "config" / "settings.yaml"))
    s.research.mock_hallucination_rate = 0.0
    store.load_prices(date.fromisoformat(info["last_day"]))
    llm = _llm(s)
    return {"s": s, "ips": ips, "universe": universe, "store": store, "llm": llm, "path": path,
            "last_day": date.fromisoformat(info["last_day"]),
            "pipe": Pipeline(s, ips, universe, store, llm)}
