"""Data loading, cleaning, model selection and prediction helpers.

Everything the Streamlit app needs lives here so it can be tested without a UI.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data.csv"
FEATURES = ["Study_Hours", "Attendance", "Previous_Score"]
TARGET = "Result"
CLASSES = ["Fail", "Pass"]  # index 0 = Fail, index 1 = Pass

FEATURE_LABELS = {
    "Study_Hours": "Study hours / day",
    "Attendance": "Attendance %",
    "Previous_Score": "Previous score",
}
# Valid ranges. Values outside are treated as bad data (cleaning) or rejected (prediction).
LIMITS = {"Study_Hours": (0.0, 24.0), "Attendance": (0.0, 100.0), "Previous_Score": (0.0, 100.0)}
# "What if the student improved by this much?" step sizes used for suggestions.
STEPS = {"Study_Hours": 1.0, "Attendance": 5.0, "Previous_Score": 5.0}

# Upper bounds used when suggesting a realistic path to passing (24 study hours would not be realistic).
GOAL_CAPS = {"Study_Hours": 8.0, "Attendance": 100.0, "Previous_Score": 100.0}

MIN_ROWS = 20
MIN_PER_CLASS = 5
MAX_BATCH_ROWS = 10_000


# --------------------------------------------------------------------------- data
def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read a CSV from a path or file-like object."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean a dataset.

    * strips column names, normalises the ``Result`` labels (``" pass "`` -> ``Pass``)
    * drops rows without a valid Pass/Fail label and exact duplicate rows
    * turns non-numeric or out-of-range feature values into NaN, then fills with the median
    * raises ``ValueError`` with a readable message if the data cannot be used
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(FEATURES + [TARGET])} (Student_ID is optional)."
        )

    df[TARGET] = df[TARGET].astype("string").str.strip().str.title()
    df = df[df[TARGET].isin(CLASSES)].copy()
    df[TARGET] = df[TARGET].astype(object)
    df = df.drop_duplicates().reset_index(drop=True)

    for col in FEATURES:
        lo, hi = LIMITS[col]
        values = pd.to_numeric(df[col], errors="coerce")
        df[col] = values.where(values.between(lo, hi))
        if df[col].isna().all():
            raise ValueError(f"Column '{col}' has no valid numeric values between {lo:g} and {hi:g}.")
        df[col] = df[col].fillna(df[col].median())

    counts = df[TARGET].value_counts()
    if len(df) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} usable rows to train a model (found {len(df)}).")
    for label in CLASSES:
        if counts.get(label, 0) < MIN_PER_CLASS:
            raise ValueError(f"Need at least {MIN_PER_CLASS} '{label}' examples (found {counts.get(label, 0)}).")
    return df


def summary_stats(df: pd.DataFrame) -> dict:
    passed = int((df[TARGET] == "Pass").sum())
    total = len(df)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0.0,
        "avg_study_hours": float(np.mean(df["Study_Hours"])),
        "avg_attendance": float(np.mean(df["Attendance"])),
        "avg_previous_score": float(np.mean(df["Previous_Score"])),
    }


# --------------------------------------------------------------------------- training
def _candidates(random_state: int) -> dict:
    """Candidate models, ordered simplest -> most complex (used to break ties)."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=random_state)),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=3, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=2, learning_rate=0.1, random_state=random_state
        ),
    }


def train_model(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42) -> dict:
    """Compare candidate models with cross-validation, then evaluate the winner on a held-out test set.

    Model selection uses only the training split, so the test set stays unseen.
    If a simpler model is within 1 percentage point of the best, the simpler one wins.
    """
    X = df[FEATURES]
    y = df[TARGET].map({"Fail": 0, "Pass": 1}).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    n_splits = int(max(2, min(5, y_train.value_counts().min())))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=3, random_state=random_state)
    candidates = _candidates(random_state)

    cv_results = {}
    for name, est in candidates.items():
        scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="accuracy")
        cv_results[name] = {"mean": float(scores.mean()), "std": float(scores.std())}

    best = max(cv_results, key=lambda n: cv_results[n]["mean"])
    chosen = next(n for n in candidates if cv_results[n]["mean"] >= cv_results[best]["mean"] - 0.01)

    model = candidates[chosen]
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    try:
        auc = float(roc_auc_score(y_test, proba))
        fpr, tpr, _ = roc_curve(y_test, proba)
    except ValueError:  # only one class in the test split
        auc, fpr, tpr = float("nan"), np.array([0, 1]), np.array([0, 1])

    imp = permutation_importance(
        model, X_test, y_test, n_repeats=20, random_state=random_state, scoring="accuracy"
    ).importances_mean
    imp = pd.Series(np.clip(imp, 0, None), index=FEATURES)
    imp = (imp / imp.sum()) if imp.sum() > 0 else imp
    imp = imp.sort_values(ascending=False)

    majority = float(max(y_test.mean(), 1 - y_test.mean()))
    return {
        "model": model,
        "name": chosen,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": auc,
        "roc": (fpr, tpr),
        "baseline_accuracy": majority,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]),
        "report": classification_report(
            y_test, pred, labels=[0, 1], target_names=CLASSES, output_dict=True, zero_division=0
        ),
        "cv": cv_results,
        "cv_folds": f"{n_splits}-fold x 3 repeats",
        "feature_importance": imp,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


# --------------------------------------------------------------------------- prediction
def validate_inputs(study_hours, attendance, previous_score) -> dict:
    """Return clean float inputs or raise ``ValueError``."""
    raw = {"Study_Hours": study_hours, "Attendance": attendance, "Previous_Score": previous_score}
    clean = {}
    for key, value in raw.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{FEATURE_LABELS[key]} must be a number.") from None
        lo, hi = LIMITS[key]
        if not np.isfinite(number) or not lo <= number <= hi:
            raise ValueError(f"{FEATURE_LABELS[key]} must be between {lo:g} and {hi:g}.")
        clean[key] = number
    return clean


def _prob(model, values: dict) -> float:
    X = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    return float(model.predict_proba(X)[0][1])


def predict_student(model, study_hours, attendance, previous_score):
    """Return ``(label, probability_of_pass)``."""
    prob = _prob(model, validate_inputs(study_hours, attendance, previous_score))
    return ("Pass" if prob >= 0.5 else "Fail"), prob


def risk_level(prob_pass: float) -> dict:
    """Translate pass-probability into a human-friendly risk band."""
    if prob_pass >= 0.75:
        return {"key": "low", "label": "Low risk"}
    if prob_pass >= 0.5:
        return {"key": "moderate", "label": "Moderate risk"}
    if prob_pass >= 0.25:
        return {"key": "high", "label": "High risk"}
    return {"key": "critical", "label": "Critical risk"}


def explain_prediction(model, df: pd.DataFrame, study_hours, attendance, previous_score) -> pd.DataFrame:
    """Per-feature effect on the pass probability versus an 'average' student.

    For each feature we swap the student's value for the dataset average and measure how much
    the pass probability changes. Works for any model type. Positive = helps, negative = hurts.
    """
    vals = validate_inputs(study_hours, attendance, previous_score)
    full = _prob(model, vals)
    averages = df[FEATURES].mean()
    rows = []
    for f in FEATURES:
        alt = dict(vals)
        alt[f] = float(averages[f])
        rows.append(
            {
                "feature": f,
                "label": FEATURE_LABELS[f],
                "value": vals[f],
                "average": float(averages[f]),
                "impact": full - _prob(model, alt),
            }
        )
    out = pd.DataFrame(rows)
    return out.reindex(out["impact"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def suggest_improvements(model, study_hours, attendance, previous_score) -> list[dict]:
    """What-if suggestions: how much does a realistic improvement in each factor raise pass chance?"""
    vals = validate_inputs(study_hours, attendance, previous_score)
    base = _prob(model, vals)
    ideas, combined, any_change = [], dict(vals), False
    for f in FEATURES:
        new = min(vals[f] + STEPS[f], LIMITS[f][1])
        if new <= vals[f]:
            continue
        any_change = True
        combined[f] = new
        p = _prob(model, {**vals, f: new})
        ideas.append({"feature": f, "label": FEATURE_LABELS[f], "delta": new - vals[f], "new_prob": p, "gain": p - base})
    ideas.sort(key=lambda d: d["gain"], reverse=True)
    if any_change and len(ideas) > 1:
        p = _prob(model, combined)
        ideas.append({"feature": "ALL", "label": "All of the above", "delta": None, "new_prob": p, "gain": p - base})
    return ideas


def path_to_pass(model, study_hours, attendance, previous_score, max_multiple: int = 12) -> dict | None:
    """Smallest balanced improvement (all three factors together) that lifts a failing student to >= 50%.

    Returns ``{"values": {...}, "prob": float}`` or ``None`` if the student already passes or even the
    realistic caps (see ``GOAL_CAPS``) would not be enough.
    """
    vals = validate_inputs(study_hours, attendance, previous_score)
    if _prob(model, vals) >= 0.5:
        return None
    for k in range(1, max_multiple + 1):
        cand = {f: max(vals[f], min(vals[f] + STEPS[f] * k, GOAL_CAPS[f])) for f in FEATURES}
        p = _prob(model, cand)
        if p >= 0.5:
            return {"values": cand, "prob": p}
    return None


def out_of_range(df: pd.DataFrame, study_hours, attendance, previous_score) -> list[str]:
    """Describe any input that lies outside the range of the training data (the model would be extrapolating)."""
    vals = validate_inputs(study_hours, attendance, previous_score)
    notes = []
    for f in FEATURES:
        lo, hi = float(df[f].min()), float(df[f].max())
        if not lo <= vals[f] <= hi:
            notes.append(f"{FEATURE_LABELS[f]} ({vals[f]:g}) is outside the {lo:g}-{hi:g} range the model was trained on")
    return notes


def predict_batch(model, raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Predict for many students at once.

    Returns ``(results, issues)``. Invalid rows are skipped and described in ``issues``.
    Raises ``ValueError`` if required columns are missing or the file is too large/empty.
    """
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}.")
    if df.empty:
        raise ValueError("The file has no rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise ValueError(f"Too many rows ({len(df):,}). The limit is {MAX_BATCH_ROWS:,}.")

    num = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in FEATURES})
    ok = pd.Series(True, index=df.index)
    issues = []
    for c in FEATURES:
        lo, hi = LIMITS[c]
        bad = ~num[c].between(lo, hi)
        for idx in df.index[bad & ok]:
            issues.append(f"Row {idx + 2}: {FEATURE_LABELS[c]} is missing or outside {lo:g}-{hi:g}.")
        ok &= ~bad

    if not ok.any():
        raise ValueError("None of the rows contain valid values.")

    prob = model.predict_proba(num.loc[ok, FEATURES])[:, 1]
    out = df.loc[ok].copy()
    out["Pass_Probability"] = np.round(prob, 3)
    out["Prediction"] = np.where(prob >= 0.5, "Pass", "Fail")
    out["Risk"] = [risk_level(p)["label"] for p in prob]
    return out.reset_index(drop=True), issues


if __name__ == "__main__":
    data = clean_data(load_data())
    res = train_model(data)
    print(f"Selected: {res['name']}  |  test accuracy {res['accuracy']:.2%}  |  ROC-AUC {res['roc_auc']:.3f}")
    for name, r in res["cv"].items():
        print(f"  CV {name:<20} {r['mean']:.3f} +/- {r['std']:.3f}")
    print(res["confusion_matrix"])
