"""Run one portfolio end to end: refresh the data, make today's proposal, backtest it, open the dashboard.

From the project folder, in cmd or PowerShell:

    .venv\\Scripts\\python.exe scripts\\run_portfolio.py                 the 30-stock portfolio (config/settings.yaml)
    .venv\\Scripts\\python.exe scripts\\run_portfolio.py --config config/demo_volatile.yaml       the 8-stock demo
    .venv\\Scripts\\python.exe scripts\\run_portfolio.py --dry-run       show the steps without running them

Set ANTHROPIC_API_KEY in the same window first, or use --llm mock (the free keyword reader).
The research model is Claude Haiku 5.5 unless --model says otherwise: its replies for the
30 stocks are mostly cached already, so a rerun costs about a dollar. The previous backtest
is kept: its folder is renamed backtest_<date-time> just before the new one is written.
A step that fails stops the script; run it again and the LLM replies already received come
from the cache.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llmbl.config import load_settings, load_universe  # noqa: E402


def keep_previous(folder: Path, dry_run: bool) -> None:
    """Rename an existing backtest folder so the new run does not overwrite it."""
    if not folder.exists():
        return
    kept = folder.with_name(f"{folder.name}_{datetime.fromtimestamp(folder.stat().st_mtime):%Y%m%d-%H%M%S}")
    print(f"    keeping the previous backtest as {kept.relative_to(ROOT)}")
    if not dry_run:
        folder.rename(kept)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/settings.yaml", help="settings file (default: the 30-stock portfolio)")
    ap.add_argument("--model", default="claude-haiku-5-5", help="research model (default: Claude Haiku 5.5)")
    ap.add_argument("--llm", choices=["anthropic", "mock"], default="anthropic", help="mock: the free keyword reader")
    ap.add_argument("--start", help="backtest start date (default: backtest.start in the settings)")
    ap.add_argument("--batch", action="store_true",
                    help="send the backtest's new requests as one Message Batch first (half price, can take an hour)")
    ap.add_argument("--skip-fetch", action="store_true", help="use the data already downloaded")
    ap.add_argument("--skip-run", action="store_true", help="no proposal for today")
    ap.add_argument("--skip-backtest", action="store_true", help="no backtest")
    ap.add_argument("--no-dashboard", action="store_true", help="do not open the dashboard at the end")
    ap.add_argument("--dry-run", action="store_true", help="print the steps without running them")
    a = ap.parse_args()

    os.chdir(ROOT)
    paid = a.llm == "anthropic"
    if paid and not os.environ.get("ANTHROPIC_API_KEY") and not a.dry_run:
        print("ANTHROPIC_API_KEY is not set in this window. Set it first\n"
              "  cmd:        set ANTHROPIC_API_KEY=sk-ant-...\n"
              '  PowerShell: $env:ANTHROPIC_API_KEY = "sk-ant-..."\n'
              "or run with --llm mock (the free keyword reader).", file=sys.stderr)
        return 2
    s = load_settings(a.config)
    cfg = ["--config", a.config]
    llm = ["--llm", a.llm] + (["--model", a.model] if paid else [])
    start = ["--start", a.start] if a.start else []
    steps: list[tuple[str, list[str]]] = []
    if not a.skip_fetch:
        steps.append(("Refresh prices and filings", ["fetch", "--history", *cfg]))
    if not a.skip_run:
        steps.append(("Today's proposal", ["run", *cfg, *llm]))
    if not a.skip_backtest:
        if a.batch and paid:
            steps.append(("Batch the backtest's new LLM requests (half price)", ["prefetch", *cfg, *llm, *start]))
        steps.append(("Backtest", ["backtest", *cfg, *llm, *start]))
    if not a.no_dashboard:
        steps.append(("Dashboard", ["dashboard", *cfg]))

    n = len(load_universe(s.path(s.universe_file)))
    print(f"Portfolio: {a.config} ({n} stocks), research: {a.model if paid else 'keyword reader (free)'}")
    t0 = time.time()
    for i, (label, args) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {label}: python -m llmbl {' '.join(args)}", flush=True)
        if args[0] == "backtest":
            keep_previous(s.path(s.output_dir) / "backtest", a.dry_run)
        if a.dry_run:
            continue
        rc = subprocess.call([sys.executable, "-m", "llmbl", *args])
        if rc:
            print(f"\nStopped: '{label}' failed (exit code {rc}). Fix the cause and run the script again; "
                  f"LLM replies already received come from the cache.", file=sys.stderr)
            return rc
    print(f"\nDone in {(time.time() - t0) / 60:.0f} min. Proposals and the backtest are in {s.path(s.output_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
