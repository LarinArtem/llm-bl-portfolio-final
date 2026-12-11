"""Static charts for the memo and the backtest summary (PNG, light surface).

Colours are the first three slots of a palette validated for colour-vision
deficiency; the benchmark is drawn in neutral grey because it is the reference,
not a competing series. Lines are also labelled at their ends, so identity
never depends on colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e7e6e2", "#8a8983"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def growth_chart(nav: pd.DataFrame, labels: dict[str, str], path: str | Path, title: str,
                 subtitle: str = "") -> None:
    """Growth of 1 for each strategy. `labels` maps column -> display name, in
    plotting order; a column called 'benchmark' is drawn in grey."""
    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    colors = iter(SERIES)
    ends = []
    for col, name in labels.items():
        s = nav[col] / nav[col].iloc[0]
        c = NEUTRAL if col == "benchmark" else next(colors)
        ax.plot(s.index, s.values, color=c, linewidth=1.15 if col != "benchmark" else 0.95,  # ~2px at 150 dpi
                solid_capstyle="round", solid_joinstyle="round", label=name, zorder=2 if col == "benchmark" else 3)
        ends.append((float(s.iloc[-1]), name))
    # end labels, nudged apart so they never overlap
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.045
    ends.sort()
    placed = []
    for y, name in ends:
        y_lab = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
        placed.append(y_lab)
        ax.annotate(f"{name}  {y:.2f}", xy=(nav.index[-1], y), xytext=(8, (y_lab - y) / (hi - lo) * 300),
                    textcoords="offset points", color=INK, fontsize=8.5, va="center",
                    arrowprops=dict(arrowstyle="-", color=GRID, linewidth=1) if y_lab != y else None)
    ax.set_ylabel("Growth of 1 (net of trading costs)", color=INK2, fontsize=9)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=len(labels), frameon=False, fontsize=9,
                    labelcolor=INK, handlelength=1.4, columnspacing=1.6)
    for line in leg.get_lines():
        line.set_linewidth(2.2)
    fig.suptitle(title, x=0.06, y=0.975, ha="left", color=INK, fontsize=12, fontweight="bold")
    if subtitle:
        fig.text(0.06, 0.895, subtitle, color=INK2, fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.80, top=0.80, bottom=0.08)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def trades_chart(trades: pd.DataFrame, path: str | Path, title: str, subtitle: str = "") -> None:
    """Proposed change in weight by name, largest buys at the top."""
    t = trades[trades["trade"].abs() > 1e-6].sort_values("trade")
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(2.2, 0.3 * len(t) + 1.3)), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.barh(t.index, t["trade"] * 100, height=0.6, color=SERIES[0])
    ax.axvline(0, color=INK2, linewidth=1)
    span = max(t["trade"].abs().max() * 100, 0.1)
    for name, v in (t["trade"] * 100).items():
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), name, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=INK)
    ax.set_xlim(-span * 1.2, span * 1.2)
    ax.set_xlabel("Change in portfolio weight, percentage points (positive = buy)", color=INK2, fontsize=9)
    ax.spines["bottom"].set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    if subtitle:
        fig.text(0.02, 1 - 0.62 / fig.get_figheight(), subtitle, color=INK2, fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.97, top=1 - 0.85 / fig.get_figheight(), bottom=0.7 / fig.get_figheight())
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
