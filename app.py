"""Streamlit frontend for the Student Performance Predictor.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import math

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import charts
import model as ml
from themes import DEFAULT_THEME, THEMES, build_css

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- helpers
def show(html: str) -> None:
    """Render an HTML snippet. Lines are joined so Markdown never mistakes indentation for code."""
    st.markdown(" ".join(line.strip() for line in html.splitlines() if line.strip()), unsafe_allow_html=True)


def plot(fig) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def kpi(icon: str, label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (
        f'<div class="kpi {tone}"><div class="kpi-icon">{icon}</div><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'
    )


def kpi_grid(cards: list[str], five: bool = False) -> None:
    show(f'<div class="kpi-grid{" five" if five else ""}">{"".join(cards)}</div>')


def heading(title: str, sub: str = "") -> None:
    show(f'<div class="section-title">{title}</div><div class="section-sub">{sub}</div>')


def table_html(df: pd.DataFrame, max_rows: int = 25) -> str:
    """Theme-able HTML table (escaped, so uploaded cell contents can never inject markup)."""
    body = df.head(max_rows).to_html(
        index=False, classes="tbl", border=0, escape=True, float_format=lambda v: f"{v:g}"
    )
    body = body.replace(">Pass<", '><span class="b-pass">Pass</span><').replace(
        ">Fail<", '><span class="b-fail">Fail</span><'
    )
    return '<div class="tbl-wrap">' + " ".join(line.strip() for line in body.splitlines()) + "</div>"


@st.cache_resource(show_spinner="Training and comparing models…")
def get_bundle(data_bytes: bytes | None):
    raw = ml.load_data(io.BytesIO(data_bytes)) if data_bytes else ml.load_data()
    df = ml.clean_data(raw)
    return {"df": df, "result": ml.train_model(df), "stats": ml.summary_stats(df)}


# --------------------------------------------------------------------------- sidebar + theme
with st.sidebar:
    st.markdown("### 🎨 Theme")
    theme_name = st.selectbox(
        "Dashboard theme", list(THEMES), key="theme", label_visibility="collapsed",
        format_func=lambda n: f"{THEMES[n]['icon']}  {n}",
    )
    upload = st.file_uploader(
        "Train on your own data (CSV)", type="csv", key="train_csv",
        help="Needs the columns Study_Hours, Attendance, Previous_Score and Result (Pass/Fail).",
    )

theme = THEMES.get(theme_name, THEMES[DEFAULT_THEME])
st.markdown(build_css(theme), unsafe_allow_html=True)

data_note = "Built-in sample dataset"
try:
    bundle = get_bundle(upload.getvalue() if upload is not None else None)
    if upload is not None:
        data_note = f"Your file: {upload.name}"
except ValueError as exc:
    st.sidebar.error(f"Could not use that file: {exc}")
    bundle = get_bundle(None)

df, result, stats = bundle["df"], bundle["result"], bundle["stats"]
model = result["model"]

with st.sidebar:
    swatches = "".join(
        f'<div class="swatch" style="background:{theme[k]}"></div>'
        for k in ("primary", "primary2", "good", "bad", "warn")
    )
    show(f'<div class="swatches">{swatches}</div><div class="brand-sub">{theme["tagline"]}</div>')
    show(
        f'<div class="side-card"><b>Model</b><br>{result["name"]}<br><br><b>Test accuracy</b><br>{result["accuracy"]:.1%}'
        f'<br><br><b>Data</b><br>{data_note} · {stats["total"]} students</div>'
    )
    st.caption("Educational demo. Predictions are statistical estimates, not decisions about real students.")

# --------------------------------------------------------------------------- hero
show(
    f'<div class="hero"><h1>🎓 Student Performance Predictor</h1>'
    f"<p>Estimate whether a student is likely to pass or fail from study habits, attendance and past results, "
    f"and see exactly why.</p>"
    f'<span class="pill">🤖 {result["name"]}</span><span class="pill">🎯 {result["accuracy"]:.0%} test accuracy</span>'
    f'<span class="pill">👩‍🎓 {stats["total"]} students</span><span class="pill">{theme["icon"]} {theme_name} theme</span></div>'
)

tab_dash, tab_predict, tab_insights, tab_batch, tab_about = st.tabs(
    ["📊 Dashboard", "🔮 Predict", "🧠 Model insights", "📁 Batch predict", "ℹ️ About"]
)

# --------------------------------------------------------------------------- tab: dashboard
with tab_dash:
    kpi_grid(
        [
            kpi("👩‍🎓", "Total students", f"{stats['total']}", "in the dataset"),
            kpi("✅", "Passed", f"{stats['passed']}", f"{stats['pass_rate']:.0%} of students", "good"),
            kpi("❌", "Failed", f"{stats['failed']}", f"{1 - stats['pass_rate']:.0%} of students", "bad"),
            kpi("🎯", "Model accuracy", f"{result['accuracy']:.0%}", f"on {result['test_size']} unseen students", "warn"),
        ]
    )
    kpi_grid(
        [
            kpi("📚", "Avg study hours", f"{stats['avg_study_hours']:.1f} h", "per day"),
            kpi("🗓️", "Avg attendance", f"{stats['avg_attendance']:.1f}%", "of classes"),
            kpi("📝", "Avg previous score", f"{stats['avg_previous_score']:.1f}", "out of 100"),
            kpi("📈", "Pass rate", f"{stats['pass_rate']:.0%}", "overall"),
        ]
    )

    c1, c2 = st.columns([1, 1.4], gap="large")
    with c1:
        plot(charts.donut_pass_fail(theme, stats["passed"], stats["failed"]))
    with c2:
        feature = st.selectbox(
            "Explore the distribution of", ml.FEATURES, format_func=lambda f: ml.FEATURE_LABELS[f], key="dist_feature"
        )
        plot(charts.hist_by_result(theme, df, feature))

    c3, c4 = st.columns([1.4, 1], gap="large")
    with c3:
        plot(charts.scatter_students(theme, df))
    with c4:
        plot(charts.corr_heatmap(theme, df))

    heading("🔎 Student explorer", "Filter the dataset, then download what you see.")
    f1, f2, f3 = st.columns(3)
    outcomes = f1.multiselect("Result", ["Pass", "Fail"], default=["Pass", "Fail"], key="f_result")
    att_range = f2.slider("Attendance %", 0, 100, (0, 100), key="f_att")
    max_hours = float(math.ceil(df["Study_Hours"].max()))
    hours_range = f3.slider("Study hours", 0.0, max_hours, (0.0, max_hours), 0.5, key="f_hours")

    view = df[
        df[ml.TARGET].isin(outcomes)
        & df["Attendance"].between(*att_range)
        & df["Study_Hours"].between(*hours_range)
    ]
    show(table_html(view, 25))
    st.caption(f"Showing {min(len(view), 25)} of {len(view)} matching students.")
    st.download_button("⬇️ Download filtered data (CSV)", view.to_csv(index=False), "students_filtered.csv", "text/csv")

# --------------------------------------------------------------------------- tab: predict
PRESETS = {
    "🌱 Struggling": (1.0, 50, 40),
    "⚖️ Average": (3.5, 72, 60),
    "🚀 High achiever": (6.0, 92, 85),
}
for key, default in (("study", 3.5), ("att", 75), ("prev", 60)):
    st.session_state.setdefault(key, default)


def apply_preset(values: tuple) -> None:
    st.session_state.study, st.session_state.att, st.session_state.prev = values


with tab_predict:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        heading("Student profile", "Move the sliders - the prediction updates instantly.")
        preset_cols = st.columns(len(PRESETS))
        for col, (label, values) in zip(preset_cols, PRESETS.items()):
            col.button(label, on_click=apply_preset, args=(values,), key=f"preset_{label}")
        study = st.slider("📚 Daily study hours", 0.0, 12.0, step=0.5, key="study")
        attendance = st.slider("🗓️ Attendance (%)", 0, 100, step=1, key="att")
        previous = st.slider("📝 Previous exam score", 0, 100, step=1, key="prev")

    inputs = ml.validate_inputs(study, attendance, previous)
    label, prob = ml.predict_student(model, study, attendance, previous)
    risk = ml.risk_level(prob)

    with right:
        confidence = prob if label == "Pass" else 1 - prob
        if label == "Pass":
            title, css = "✅ Likely to PASS", "pass"
        else:
            title, css = "⚠️ Likely to FAIL", "fail"
        show(
            f'<div class="banner {css}"><div class="banner-title">{title}</div>'
            f'<div class="banner-sub">Model confidence {confidence:.0%} · pass probability {prob:.0%}</div>'
            f'<span class="risk {risk["key"]}">{risk["label"]}</span></div>'
        )
        plot(charts.gauge(theme, prob))
        extrapolating = ml.out_of_range(df, study, attendance, previous)
        if extrapolating:
            show(
                '<div class="note">⚠️ <b>Treat with caution:</b> ' + "; ".join(extrapolating)
                + ". The model has no examples like this, so it is extrapolating.</div>"
            )

    d1, d2 = st.columns(2, gap="large")
    with d1:
        explanation = ml.explain_prediction(model, df, study, attendance, previous)
        plot(charts.impact_bars(theme, explanation))
    with d2:
        heading("💡 How could this student improve?", "Estimated change in pass chance for each realistic step.")
        ICONS = {"Study_Hours": "📚", "Attendance": "🗓️", "Previous_Score": "📝", "ALL": "🚀"}
        PHRASES = {
            "Study_Hours": lambda d: f"Study {d:g} more hour per day",
            "Attendance": lambda d: f"Attend {d:g}% more classes",
            "Previous_Score": lambda d: f"Improve exam performance by {d:g} points",
        }
        if prob >= 0.97:
            show('<div class="note">🎉 This is already a very strong profile. Keep up the current habits!</div>')
        else:
            ideas = [i for i in ml.suggest_improvements(model, study, attendance, previous) if i["gain"] > 0.001]
            for idea in ideas[:4]:
                text = "Do all of the above together" if idea["feature"] == "ALL" else PHRASES[idea["feature"]](idea["delta"])
                gain_pts = idea["gain"] * 100
                gain_txt = f"+{gain_pts:.0f} pts" if gain_pts >= 1 else f"+{gain_pts:.1f} pts"
                show(
                    f'<div class="tip"><div class="tip-icon">{ICONS[idea["feature"]]}</div>'
                    f'<div class="tip-main">{text}<span>pass chance would be about {idea["new_prob"]:.0%}</span></div>'
                    f'<div class="tip-gain">{gain_txt}</div></div>'
                )
            if label == "Fail":
                path = ml.path_to_pass(model, study, attendance, previous)
                if path:
                    v = path["values"]
                    show(
                        f'<div class="note">🧭 <b>A realistic path to passing:</b> about {v["Study_Hours"]:.1f} study hours a day, '
                        f'{v["Attendance"]:.0f}% attendance and an exam score near {v["Previous_Score"]:.0f} would lift the '
                        f'pass chance to roughly {path["prob"]:.0%}. Small tweaks alone barely move a prediction this low.</div>'
                    )
                else:
                    show(
                        '<div class="note">🧭 Even large improvements in these three factors would not reach a pass in this '
                        "model. A conversation with a teacher or mentor about extra support is the best next step.</div>"
                    )
            st.caption("These are patterns in the training data, not guaranteed outcomes.")

    plot(charts.comparison_bars(theme, inputs, df))
    with st.expander("📍 Where does this student sit among the cohort?"):
        plot(charts.scatter_students(theme, df, inputs))

# --------------------------------------------------------------------------- tab: insights
with tab_insights:
    heading("Model performance", f"{result['name']} - chosen automatically by cross-validation.")
    kpi_grid(
        [
            kpi("🎯", "Accuracy", f"{result['accuracy']:.1%}", f"baseline {result['baseline_accuracy']:.0%}"),
            kpi("🔬", "Precision", f"{result['precision']:.1%}", "predicted Pass that passed", "good"),
            kpi("🧲", "Recall", f"{result['recall']:.1%}", "real passes found", "good"),
            kpi("⚖️", "F1 score", f"{result['f1']:.1%}", "precision/recall balance", "warn"),
            kpi("📈", "ROC-AUC", f"{result['roc_auc']:.2f}", "1.0 = perfect ranking"),
        ],
        five=True,
    )
    show(
        f'<div class="note">Tested on <b>{result["test_size"]}</b> students the model never saw during training '
        f'(trained on {result["train_size"]}). Always guessing the most common outcome would score '
        f'{result["baseline_accuracy"]:.0%}, so the model adds real signal. With a dataset this size the accuracy '
        f'can move a few points either way.</div>'
    )

    i1, i2 = st.columns(2, gap="large")
    with i1:
        plot(charts.cv_bars(theme, result["cv"], result["name"]))
        st.caption(f"Cross-validation: {result['cv_folds']}, training data only. Bars show mean ± standard deviation.")
    with i2:
        plot(charts.importance_bars(theme, result["feature_importance"]))
        st.caption("Permutation importance on the test set.")

    i3, i4 = st.columns(2, gap="large")
    with i3:
        plot(charts.confusion_heatmap(theme, result["confusion_matrix"]))
    with i4:
        plot(charts.roc_curve_fig(theme, result["roc"], result["roc_auc"]))

    heading("Classification report")
    report = pd.DataFrame(result["report"]).T.round(2)
    report["support"] = report["support"].astype(int)
    report.insert(0, "class", report.index)
    show(table_html(report, 10))

# --------------------------------------------------------------------------- tab: batch
with tab_batch:
    heading("Predict for a whole class", "Upload a CSV and get a prediction for every student.")
    template = pd.DataFrame(
        {
            "Student_ID": ["A01", "A02", "A03"],
            "Study_Hours": [2.0, 4.5, 6.0],
            "Attendance": [60, 82, 95],
            "Previous_Score": [45, 66, 88],
        }
    )
    b1, b2 = st.columns([1, 2], gap="large")
    with b1:
        st.download_button("⬇️ Download CSV template", template.to_csv(index=False), "batch_template.csv", "text/csv")
        st.caption("Required columns: Study_Hours, Attendance, Previous_Score. Student_ID and any extra columns are kept.")
    with b2:
        batch_file = st.file_uploader("Upload students (CSV)", type="csv", key="batch_csv")

    if batch_file is not None:
        try:
            predictions, issues = ml.predict_batch(model, pd.read_csv(batch_file))
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(f"Could not process that file: {exc}")
        else:
            n_pass = int((predictions["Prediction"] == "Pass").sum())
            kpi_grid(
                [
                    kpi("👩‍🎓", "Students scored", f"{len(predictions)}", "valid rows"),
                    kpi("✅", "Predicted to pass", f"{n_pass}", "", "good"),
                    kpi("❌", "Predicted to fail", f"{len(predictions) - n_pass}", "", "bad"),
                    kpi("🚨", "High / critical risk", f"{int(predictions['Risk'].isin(['High risk', 'Critical risk']).sum())}", "need support", "warn"),
                ]
            )
            show(table_html(predictions, 50))
            st.caption(f"Showing {min(len(predictions), 50)} of {len(predictions)} rows. Download for the full list.")
            st.download_button("⬇️ Download predictions (CSV)", predictions.to_csv(index=False), "predictions.csv", "text/csv")
            if issues:
                with st.expander(f"⚠️ {len(issues)} row(s) skipped"):
                    for line in issues[:50]:
                        st.write(line)

# --------------------------------------------------------------------------- tab: about
with tab_about:
    heading("How it works")
    st.markdown(
        f"""
1. **Load and clean** - labels are normalised, duplicates and impossible values removed, gaps filled with the median.
2. **Split** - 75% training / 25% test (stratified, fixed seed), so results are repeatable.
3. **Compare models** - Logistic Regression, Random Forest and Gradient Boosting are scored with repeated cross-validation on the training data. The simplest model within one point of the best wins.
4. **Evaluate** - the winner is tested once on the held-out students (accuracy, precision, recall, F1, ROC-AUC, confusion matrix).
5. **Predict and explain** - for a new student the model returns a pass probability (≥ 50% = Pass). The "drivers" chart swaps each factor for the class average to show how much it moved the result.

**Currently selected:** {result["name"]} · **Features:** study hours, attendance, previous score.
"""
    )
    heading("Good to know")
    show(
        '<div class="note">The built-in data is <b>synthetic</b>, generated by a rule plus random noise. It demonstrates the '
        "workflow but is not evidence about real students. Use predictions to start a supportive conversation, never as a "
        "sole basis for a decision about a person.</div>"
    )
    show(f'<div class="footer">Student Performance Predictor · {theme["icon"]} {theme_name} theme</div>')
