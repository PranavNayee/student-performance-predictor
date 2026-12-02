"""Data analysis with Pandas and NumPy.  Run:  python analysis.py   (works from any folder)

Prints a summary to the console and saves a 2x2 chart to assets/analysis.png.
Pass a theme name to restyle the chart:  python analysis.py Sunset
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import charts
import model as ml
from themes import DEFAULT_THEME, THEMES

ROOT = Path(__file__).parent
OUT = ROOT / "assets" / "analysis.png"


def main(theme_name: str = DEFAULT_THEME) -> None:
    theme = THEMES.get(theme_name, THEMES[DEFAULT_THEME])
    raw = ml.load_data()
    print("=== Dataset preview ===")
    print(raw.head(10).to_string(index=False))
    print(f"... {len(raw)} rows x {raw.shape[1]} columns")

    print("\n=== Missing values (before cleaning) ===")
    print(raw.isna().sum().to_string())
    df = ml.clean_data(raw)
    print(f"\nRows after cleaning: {len(df)} (invalid labels, duplicates and bad values handled)")

    stats = ml.summary_stats(df)
    print("\n=== Averages ===")
    print(f"Average study hours : {stats['avg_study_hours']:.2f}")
    print(f"Average attendance  : {stats['avg_attendance']:.2f}%")
    print(f"Average prev. score : {stats['avg_previous_score']:.2f}")
    print(f"\nPassed: {stats['passed']} | Failed: {stats['failed']} | Pass rate: {stats['pass_rate']:.1%}")

    print("\n=== Averages by result ===")
    print(df.groupby(ml.TARGET)[ml.FEATURES].mean().round(2).to_string())

    print("\n=== Correlation with passing (NumPy) ===")
    passed = (df[ml.TARGET] == "Pass").astype(int).to_numpy()
    for col in ml.FEATURES:
        r = np.corrcoef(df[col].to_numpy(), passed)[0, 1]
        print(f"{ml.FEATURE_LABELS[col]:<18} r = {r:+.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.patch.set_facecolor(theme["bg"])
    charts.donut_pass_fail(theme, stats["passed"], stats["failed"], ax=axes[0, 0])
    charts.hist_by_result(theme, df, "Study_Hours", ax=axes[0, 1])
    charts.scatter_students(theme, df, ax=axes[1, 0])
    charts.corr_heatmap(theme, df, ax=axes[1, 1])
    fig.suptitle("Student performance - data analysis", color=theme["text"], fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=130, facecolor=theme["bg"])
    print(f"\nChart saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_THEME)
