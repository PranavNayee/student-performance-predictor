"""Theme-aware matplotlib charts. Every function takes a theme dict (see themes.py) and returns a Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb  # noqa: E402
from matplotlib.patches import Circle, Wedge  # noqa: E402

from model import FEATURE_LABELS, FEATURES, TARGET  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titleweight": "bold"})


# --------------------------------------------------------------------------- helpers
def _mix(c1: str, c2: str, t: float) -> str:
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return to_hex(a + (b - a) * t)


def _canvas(t: dict, size=(5.2, 3.4), ax=None):
    """Create (or reuse) an axes painted in the theme's card colour."""
    if ax is None:
        fig, ax = plt.subplots(figsize=size)
        fig.patch.set_facecolor(t["card"])
    else:
        fig = ax.figure
    ax.set_facecolor(t["card"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["border"])
    ax.tick_params(colors=t["muted"], length=0)
    ax.xaxis.label.set_color(t["muted"])
    ax.yaxis.label.set_color(t["muted"])
    ax.title.set_color(t["text"])
    ax.grid(axis="y", color=t["border"], alpha=0.55, linewidth=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def _title(ax, t, text):
    ax.set_title(text, loc="left", color=t["text"], fontsize=11, fontweight="bold", pad=10)


def _legend(ax, t, **kw):
    leg = ax.legend(frameon=False, **kw)
    for txt in leg.get_texts():
        txt.set_color(t["text"])
    return leg


# --------------------------------------------------------------------------- dashboard charts
def donut_pass_fail(t, passed: int, failed: int, ax=None):
    fig, ax = _canvas(t, (4.2, 3.6), ax)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    total = passed + failed
    if total == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", color=t["muted"], transform=ax.transAxes)
        return fig
    ax.pie(
        [passed, failed], colors=[t["good"], t["bad"]], startangle=90, counterclock=False,
        wedgeprops=dict(width=0.32, edgecolor=t["card"], linewidth=3),
    )
    ax.text(0, 0.07, f"{passed / total:.0%}", ha="center", va="center", fontsize=24, fontweight="bold", color=t["text"])
    ax.text(0, -0.2, "pass rate", ha="center", va="center", fontsize=9, color=t["muted"])
    ax.legend(
        [f"Pass  ({passed})", f"Fail  ({failed})"], loc="lower center", ncol=2,
        bbox_to_anchor=(0.5, -0.1), frameon=False, labelcolor=t["text"],
    )
    _title(ax, t, "Outcome split")
    ax.set_aspect("equal")
    return fig


def hist_by_result(t, df: pd.DataFrame, col: str, ax=None):
    fig, ax = _canvas(t, (5.6, 3.4), ax)
    bins = np.linspace(df[col].min(), df[col].max(), 14)
    ax.hist(
        [df.loc[df[TARGET] == "Pass", col], df.loc[df[TARGET] == "Fail", col]], bins=bins, stacked=True,
        color=[t["good"], t["bad"]], label=["Pass", "Fail"], edgecolor=t["card"], linewidth=1.2,
    )
    ax.set_xlabel(FEATURE_LABELS.get(col, col))
    ax.set_ylabel("Students")
    _title(ax, t, f"{FEATURE_LABELS.get(col, col)} - Pass vs Fail")
    _legend(ax, t)
    return fig


def scatter_students(t, df: pd.DataFrame, point: dict | None = None, ax=None):
    fig, ax = _canvas(t, (5.6, 3.6), ax)
    ax.grid(True, color=t["border"], alpha=0.45, linewidth=0.6)
    for label, colour in (("Pass", t["good"]), ("Fail", t["bad"])):
        d = df[df[TARGET] == label]
        ax.scatter(
            d["Attendance"], d["Previous_Score"], s=22 + d["Study_Hours"] * 16, c=colour, alpha=0.72,
            edgecolors=t["card"], linewidths=0.8, label=label,
        )
    if point:
        ax.scatter(
            [point["Attendance"]], [point["Previous_Score"]], s=260, marker="*", c=t["warn"],
            edgecolors=t["text"], linewidths=1.2, zorder=5, label="This student",
        )
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Previous score")
    _title(ax, t, "Attendance vs previous score (bubble = study hours)")
    _legend(ax, t, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8, markerscale=0.55)
    fig.subplots_adjust(bottom=0.27)
    return fig


def corr_heatmap(t, df: pd.DataFrame, ax=None):
    fig, ax = _canvas(t, (4.6, 3.6), ax)
    ax.grid(False)
    data = df[FEATURES].copy()
    data["Passed"] = (df[TARGET] == "Pass").astype(int)
    corr = data.corr()
    names = [FEATURE_LABELS.get(c, c) for c in corr.columns]
    cmap = LinearSegmentedColormap.from_list("c", [t["bad"], t["card2"], t["good"]])
    ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), [n.replace(" / ", "\n").replace(" ", "\n", 1) for n in names], fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color=t["text"], fontsize=9, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    _title(ax, t, "Correlation")
    return fig


# --------------------------------------------------------------------------- prediction charts
def gauge(t, prob: float):
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    fig.patch.set_facecolor(t["card"])
    ax.set_facecolor(t["card"])
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.38, 1.22)
    ax.set_aspect("equal")
    ax.axis("off")

    n = 60
    for i in range(n):
        a0, a1 = 180 - (i + 1) * 180 / n, 180 - i * 180 / n
        frac = (i + 0.5) / n
        colour = _mix(t["bad"], t["warn"], frac * 2) if frac < 0.5 else _mix(t["warn"], t["good"], (frac - 0.5) * 2)
        ax.add_patch(Wedge((0, 0), 1.0, a0, a1, width=0.26, facecolor=colour, edgecolor=t["card"], linewidth=0.4))

    theta = np.pi * (1 - float(np.clip(prob, 0, 1)))
    ax.plot([0, 0.76 * np.cos(theta)], [0, 0.76 * np.sin(theta)], color=t["text"], linewidth=3.2, solid_capstyle="round")
    ax.add_patch(Circle((0, 0), 0.075, facecolor=t["text"], edgecolor=t["card"], linewidth=2, zorder=5))
    ax.text(0, -0.24, f"{prob:.0%}", ha="center", va="center", fontsize=22, fontweight="bold", color=t["text"])
    ax.text(-1.0, -0.12, "0%", ha="center", color=t["muted"], fontsize=8)
    ax.text(1.0, -0.12, "100%", ha="center", color=t["muted"], fontsize=8)
    ax.text(0, 1.12, "Probability of passing", ha="center", color=t["muted"], fontsize=9)
    return fig


def comparison_bars(t, inputs: dict, df: pd.DataFrame):
    """You vs. the average passing student vs. the average failing student, one panel per factor."""
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0))
    fig.patch.set_facecolor(t["card"])
    passed = df[df[TARGET] == "Pass"][FEATURES].mean()
    failed = df[df[TARGET] == "Fail"][FEATURES].mean()
    colours = [t["primary"], t["good"], t["bad"]]
    for ax, f in zip(axes, FEATURES):
        _canvas(t, ax=ax)
        ax.grid(False)
        vals = [inputs[f], passed[f], failed[f]]
        bars = ax.bar(["You", "Avg\nPass", "Avg\nFail"], vals, color=colours, width=0.62)
        top = max(vals) * 1.25 or 1
        ax.set_ylim(0, top)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + top * 0.02, f"{v:.1f}", ha="center", va="bottom",
                    color=t["text"], fontsize=9, fontweight="bold")
        ax.set_title(FEATURE_LABELS[f], color=t["text"], fontsize=10, fontweight="bold", pad=8)
    fig.tight_layout()
    return fig


def impact_bars(t, explanation: pd.DataFrame):
    fig, ax = _canvas(t, (5.6, 2.8))
    ax.grid(axis="x", color=t["border"], alpha=0.5)
    ax.grid(axis="y", visible=False)
    ex = explanation.iloc[::-1]
    colours = [t["good"] if v >= 0 else t["bad"] for v in ex["impact"]]
    bars = ax.barh(ex["label"], ex["impact"] * 100, color=colours, height=0.55)
    ax.axvline(0, color=t["muted"], linewidth=1)
    span = max(abs(ex["impact"]).max() * 100, 1)
    ax.set_xlim(-span * 1.35, span * 1.35)
    for bar, v in zip(bars, ex["impact"] * 100):
        ax.text(v + (span * 0.04 if v >= 0 else -span * 0.04), bar.get_y() + bar.get_height() / 2, f"{v:+.0f} pts",
                va="center", ha="left" if v >= 0 else "right", color=t["text"], fontsize=9, fontweight="bold")
    ax.set_xlabel("Change in pass chance vs an average student (percentage points)")
    _title(ax, t, "What is driving this prediction?")
    return fig


# --------------------------------------------------------------------------- model charts
def cv_bars(t, cv: dict, chosen: str, ax=None):
    fig, ax = _canvas(t, (5.0, 3.4), ax)
    names = list(cv)
    means = [cv[n]["mean"] * 100 for n in names]
    stds = [cv[n]["std"] * 100 for n in names]
    colours = [t["primary"] if n == chosen else t["card2"] for n in names]
    bars = ax.bar([n.replace(" ", "\n") for n in names], means, yerr=stds, color=colours, width=0.55,
                  edgecolor=[t["primary"] if n == chosen else t["border"] for n in names], linewidth=1.2,
                  error_kw=dict(ecolor=t["muted"], capsize=4, lw=1.2))
    lo = max(0, min(means) - 12)
    ax.set_ylim(lo, 100)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, lo + 1.5, f"{m:.1f}%", ha="center", color=t["text"], fontsize=9, fontweight="bold")
    ax.set_ylabel("Cross-validated accuracy (%)")
    _title(ax, t, "Model comparison (selected = highlighted)")
    return fig


def confusion_heatmap(t, cm: np.ndarray, ax=None):
    fig, ax = _canvas(t, (4.2, 3.4), ax)
    ax.grid(False)
    cmap = LinearSegmentedColormap.from_list("cm", [t["card2"], t["primary"]])
    ax.imshow(cm, cmap=cmap)
    ax.set_xticks([0, 1], ["Predicted\nFail", "Predicted\nPass"])
    ax.set_yticks([0, 1], ["Actual\nFail", "Actual\nPass"])
    peak = cm.max() or 1
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=20, fontweight="bold",
                    color=t["on_primary"] if cm[i, j] > peak * 0.6 else t["text"])
    for s in ax.spines.values():
        s.set_visible(False)
    _title(ax, t, "Confusion matrix (test set)")
    return fig


def roc_curve_fig(t, roc, auc: float, ax=None):
    fig, ax = _canvas(t, (4.6, 3.4), ax)
    ax.grid(True, color=t["border"], alpha=0.45, linewidth=0.6)
    fpr, tpr = roc
    ax.plot([0, 1], [0, 1], "--", color=t["muted"], linewidth=1, label="Random guess")
    ax.fill_between(fpr, tpr, alpha=0.18, color=t["primary"])
    ax.plot(fpr, tpr, color=t["primary"], linewidth=2.6, label=f"Model (AUC {auc:.2f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    _title(ax, t, "ROC curve")
    _legend(ax, t, loc="lower right", fontsize=8)
    return fig


def importance_bars(t, importance: pd.Series, ax=None):
    fig, ax = _canvas(t, (5.0, 3.0), ax)
    ax.grid(axis="x", color=t["border"], alpha=0.5)
    ax.grid(axis="y", visible=False)
    imp = importance.iloc[::-1]
    bars = ax.barh([FEATURE_LABELS[i] for i in imp.index], imp.values * 100, color=t["accent"], height=0.5)
    for bar, v in zip(bars, imp.values * 100):
        ax.text(v + 1, bar.get_y() + bar.get_height() / 2, f"{v:.0f}%", va="center", color=t["text"], fontsize=9, fontweight="bold")
    ax.set_xlim(0, max(imp.max() * 100 * 1.2, 10))
    ax.set_xlabel("Share of model's predictive power")
    _title(ax, t, "Which factors matter most?")
    return fig
