"""Static charts for the README. The app draws the interactive versions."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nfl_ats.config import BREAKEVEN, FEATURE_LABELS

GOLD = "#E0B23A"
BLUE = "#3EE0FF"
MAGENTA = "#FF2E88"
CREAM = "#F3EFE4"
MUTED = "#9A9488"
BG = "#07080B"
PANEL = "#101218"
GRID = "#2A2D36"


def _style(ax, title: str) -> None:
    ax.set_facecolor(PANEL)
    ax.figure.set_facecolor(BG)
    ax.set_title(title, color=CREAM, loc="left", fontsize=13, pad=12, fontweight="medium")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#3A3D46")
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def cumulative_units(pred: pd.DataFrame, path: Path, title: str) -> None:
    frame = pred[pred["has_spread"] & pred["margin"].notna()].sort_values(["gameday", "game_id"]).copy()
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    _style(ax, title)
    x = np.arange(1, len(frame) + 1)
    ax.plot(x, frame["units_model"].cumsum(), color=GOLD, lw=2.2, label="XGBoost, every game")
    lean = frame["units_model"].where(frame["bet_prob"] >= 0.55, 0.0)
    ax.plot(x, lean.cumsum(), color=BLUE, lw=1.8, label="XGBoost, cover probability ≥ 55%")
    ax.plot(x, frame["units_ridge"].cumsum(), color=MAGENTA, lw=1.4, label="Ridge, every game")
    ax.plot(x, frame["units_home"].cumsum(), color=MUTED, lw=1.2, ls="--", label="Always home")
    fav = frame["units_fav"].fillna(0.0)
    ax.plot(x, fav.cumsum(), color="#F3EFE4", lw=1.0, ls=":", label="Always favorite")
    ax.axhline(0, color="#5C574E", lw=0.8)
    ax.set_xlabel("Decided games, in calendar order")
    ax.set_ylabel("Units, 1 unit risked at the closing price")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=CREAM, fontsize=8)
    _save(fig, path)


def calibration(table: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    _style(ax, title)
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    if not table.empty:
        ax.scatter(table["p_mean"], table["y_rate"], s=table["n"] * 1.6, color=GOLD, zorder=3)
        ax.plot(table["p_mean"], table["y_rate"], color=BLUE, lw=1.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    _save(fig, path)


def tier_bars(block: dict, path: Path, title: str) -> None:
    labels = ["Every game", "≥ 55%", "≥ 58%", "≥ 62%"]
    keys = ["all", "p55", "p58", "p62"]
    rates = [block["model"][k]["hit_rate"] for k in keys]
    ns = [block["model"][k]["decided"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    _style(ax, title)
    colors = [GOLD, BLUE, "#7FD0FF", MAGENTA]
    bars = ax.bar(labels, [0 if not np.isfinite(r) else r for r in rates], color=colors, width=0.72)
    ax.axhline(BREAKEVEN, color=MAGENTA, ls="--", lw=1.1, label="52.38% break-even at −110")
    ax.axhline(0.5, color=MUTED, ls=":", lw=1.0, label="Coin flip")
    for bar, rate, n in zip(bars, rates, ns):
        if np.isfinite(rate):
            ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.015, f"{rate:.1%}\nn={n}", ha="center", va="bottom", color=CREAM, fontsize=8)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("ATS hit rate, pushes excluded")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=CREAM, fontsize=8)
    _save(fig, path)


def rmse_bars(block: dict, path: Path, title: str) -> None:
    labels = ["Closing line", "Ridge", "XGBoost"]
    vals = [block["margin"]["rmse_market"], block["margin"]["rmse_ridge"], block["margin"]["rmse_model"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    _style(ax, title)
    ax.bar(labels, vals, color=[BLUE, MAGENTA, GOLD], width=0.66)
    for i, val in enumerate(vals):
        ax.text(i, val + 0.05, f"{val:.2f}", ha="center", color=CREAM, fontsize=10)
    ax.set_ylabel("RMSE of home margin, points")
    ymin = min(vals) - 1.2
    ax.set_ylim(max(0, ymin), max(vals) + 0.8)
    _save(fig, path)


def shap_bars(importance: pd.DataFrame, path: Path, title: str) -> None:
    frame = importance.sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    _style(ax, title)
    labels = [FEATURE_LABELS.get(name, name) for name in frame["feature"]]
    ax.barh(labels, frame["mean_abs_shap"], color=GOLD)
    ax.set_xlabel("Mean absolute SHAP, points of home margin")
    _save(fig, path)


def fair_vs_close(pred: pd.DataFrame, path: Path, title: str) -> None:
    frame = pred[pred["has_spread"] & pred["margin"].notna()]
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    _style(ax, title)
    ax.scatter(frame["spread_line"], frame["mu_xgb"], s=16, color=GOLD, alpha=0.75)
    lim = float(np.nanmax(np.abs(np.concatenate([frame["spread_line"], frame["mu_xgb"]])))) + 1
    ax.plot([-lim, lim], [-lim, lim], color=BLUE, lw=1.1, label="Model equals the close")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Closing line, points home is favored by")
    ax.set_ylabel("Model fair line, expected home margin")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=CREAM, fontsize=8)
    _save(fig, path)
