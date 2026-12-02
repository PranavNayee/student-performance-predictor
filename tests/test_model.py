"""Tests for the ML layer and theme engine.  Run:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import model as ml  # noqa: E402
from generate_data import generate  # noqa: E402
from themes import THEMES, build_css, rgba  # noqa: E402

try:
    import pytest
except ImportError:  # allows running the file without pytest installed
    pytest = None


def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc as e:
        return str(e)
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def _trained():
    df = ml.clean_data(ml.load_data())
    return df, ml.train_model(df)


# ----------------------------------------------------------------------------- data
def test_bundled_dataset_is_valid():
    df = ml.clean_data(ml.load_data())
    assert len(df) >= 60
    assert set(df[ml.TARGET]) == {"Pass", "Fail"}


def test_generator_is_deterministic_and_balanced_enough():
    a, b = generate(120, seed=7), generate(120, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert a["Result"].value_counts().min() >= 20


def test_clean_data_normalises_and_repairs():
    raw = generate(40)
    raw.loc[0, "Result"] = "  pass "          # messy label -> still usable
    raw.loc[1, "Result"] = "maybe"           # invalid label -> dropped
    raw.loc[2, "Attendance"] = 250           # impossible -> median
    raw.loc[3, "Study_Hours"] = np.nan       # missing -> median
    raw["Previous_Score"] = raw["Previous_Score"].astype(object)  # as read from a messy CSV
    raw.loc[4, "Previous_Score"] = "abc"     # non numeric -> median
    clean = ml.clean_data(raw)
    assert len(clean) == 39
    assert clean[ml.FEATURES].notna().all().all()
    assert clean["Attendance"].max() <= 100
    assert "maybe" not in set(clean[ml.TARGET])


def test_clean_data_rejects_unusable_data():
    assert "missing required column" in _raises(ValueError, ml.clean_data, pd.DataFrame({"x": [1]}))
    assert "at least" in _raises(ValueError, ml.clean_data, generate(30).head(10))
    one_class = generate(60).assign(Result="Pass")
    assert "'Fail'" in _raises(ValueError, ml.clean_data, one_class)


# ----------------------------------------------------------------------------- training
def test_training_reports_sane_metrics():
    df, res = _trained()
    assert res["name"] in res["cv"]
    assert 0.7 <= res["accuracy"] <= 1.0
    assert res["accuracy"] >= res["baseline_accuracy"] - 0.05
    assert res["confusion_matrix"].sum() == res["test_size"]
    assert res["train_size"] + res["test_size"] == len(df)
    assert 0.5 <= res["roc_auc"] <= 1.0
    assert abs(res["feature_importance"].sum() - 1.0) < 1e-9 or res["feature_importance"].sum() == 0


def test_training_is_reproducible():
    df = ml.clean_data(ml.load_data())
    a, b = ml.train_model(df), ml.train_model(df)
    assert a["name"] == b["name"] and a["accuracy"] == b["accuracy"]


def test_works_on_the_original_small_dataset():
    res = ml.train_model(ml.clean_data(generate(60)))
    assert res["confusion_matrix"].sum() == res["test_size"] == 15


# ----------------------------------------------------------------------------- prediction
def test_predictions_move_in_the_right_direction():
    _, res = _trained()
    m = res["model"]
    weak = ml.predict_student(m, 1.0, 50, 40)[1]
    strong = ml.predict_student(m, 6.0, 92, 85)[1]
    assert strong > 0.9 > 0.1 > weak
    assert ml.predict_student(m, 6.0, 92, 85)[0] == "Pass"
    assert ml.predict_student(m, 1.0, 50, 40)[0] == "Fail"


def test_input_validation():
    _, res = _trained()
    for bad in [(-1, 70, 60), (3, 101, 60), (3, 70, float("nan")), (3, 70, "abc"), (25, 70, 60), (None, 1, 1)]:
        _raises(ValueError, ml.predict_student, res["model"], *bad)
    assert ml.validate_inputs("3.5", 70, 60)["Study_Hours"] == 3.5  # numeric strings are accepted


def test_risk_levels_cover_the_range():
    assert [ml.risk_level(p)["key"] for p in (0.9, 0.6, 0.3, 0.05)] == ["low", "moderate", "high", "critical"]
    assert ml.risk_level(0.75)["key"] == "low" and ml.risk_level(0.5)["key"] == "moderate"


def test_explanation_signs_match_intuition():
    df, res = _trained()
    ex = ml.explain_prediction(res["model"], df, 0.5, 40, 30).set_index("feature")
    assert (ex["impact"] < 0).all()  # a weak student is held back by every factor
    ex = ml.explain_prediction(res["model"], df, 7, 98, 95).set_index("feature")
    assert (ex["impact"] > 0).all()


def test_suggestions_and_path_to_pass():
    df, res = _trained()
    m = res["model"]
    ideas = ml.suggest_improvements(m, 3.5, 72, 60)
    assert ideas and all(i["gain"] >= 0 for i in ideas)
    assert ideas[-1]["feature"] == "ALL" and ideas[-1]["new_prob"] >= max(i["new_prob"] for i in ideas[:-1])
    # nothing left to improve -> no suggestions at the ceiling of attendance / score
    assert all(i["feature"] == "Study_Hours" for i in ml.suggest_improvements(m, 3, 100, 100))
    # failing student gets a concrete path; passing student does not need one
    path = ml.path_to_pass(m, 1.0, 50, 40)
    assert path and path["prob"] >= 0.5 and path["values"]["Study_Hours"] <= ml.GOAL_CAPS["Study_Hours"]
    assert ml.path_to_pass(m, 6, 92, 85) is None


def test_out_of_range_warning():
    df, _ = _trained()
    assert ml.out_of_range(df, 3.5, 75, 60) == []
    assert len(ml.out_of_range(df, 0, 0, 0)) >= 2


# ----------------------------------------------------------------------------- batch
def test_batch_prediction_skips_bad_rows_and_reports_them():
    _, res = _trained()
    raw = pd.DataFrame(
        {
            "Student_ID": ["a", "b", "c", "d"],
            "Study_Hours": [1.0, 6.0, "x", 3],
            "Attendance": [50, 92, 70, 150],
            "Previous_Score": [40, 85, 60, 50],
            "Class": ["9A", "9A", "9B", "9B"],  # extra columns are preserved
        }
    )
    out, issues = ml.predict_batch(res["model"], raw)
    assert list(out["Student_ID"]) == ["a", "b"]
    assert list(out["Prediction"]) == ["Fail", "Pass"]
    assert "Class" in out.columns and out["Pass_Probability"].between(0, 1).all()
    assert len(issues) == 2 and "Row 4" in issues[0] and "Row 5" in issues[1]


def test_batch_errors():
    _, res = _trained()
    m = res["model"]
    assert "Missing" in _raises(ValueError, ml.predict_batch, m, pd.DataFrame({"a": [1]}))
    empty = pd.DataFrame(columns=ml.FEATURES)
    assert "no rows" in _raises(ValueError, ml.predict_batch, m, empty)
    allbad = pd.DataFrame({"Study_Hours": [99], "Attendance": [1], "Previous_Score": [1]})
    assert "None of the rows" in _raises(ValueError, ml.predict_batch, m, allbad)


# ----------------------------------------------------------------------------- themes
def test_every_theme_is_complete_and_renders_css():
    required = {"icon", "tagline", "mode", "bg", "surface", "card", "card2", "border", "text", "muted",
                "primary", "primary2", "accent", "on_primary", "good", "bad", "warn"}
    for name, theme in THEMES.items():
        assert required <= set(theme), name
        css = build_css(theme)
        assert "$" not in css, f"unresolved placeholder in {name}"
        assert theme["primary"] in css and css.startswith("<style>") and css.endswith("</style>")


def test_rgba_helper():
    assert rgba("#ff8000", 0.5) == "rgba(255, 128, 0, 0.5)"


def _luminance(hex_color):
    r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lin = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _contrast(a, b):
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_themes_are_readable():
    """Body text on its background and button text on both gradient colours must be legible (WCAG AA-ish)."""
    for name, t in THEMES.items():
        assert _contrast(t["text"], t["bg"]) >= 7, f"{name}: text on bg"
        assert _contrast(t["text"], t["card"]) >= 7, f"{name}: text on card"
        assert _contrast(t["muted"], t["card"]) >= 4.5, f"{name}: muted on card"
        assert _contrast(t["on_primary"], t["primary"]) >= 3.5, f"{name}: button text on primary"
        assert _contrast(t["on_primary"], t["primary2"]) >= 3.5, f"{name}: button text on primary2"
