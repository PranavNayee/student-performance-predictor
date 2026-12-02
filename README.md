# 🎓 Student Performance Predictor

A machine-learning web app that predicts whether a student is likely to **Pass** or **Fail** from daily study hours, attendance and a previous exam score, and explains *why*.

**Live demo:** `<ADD YOUR DEPLOYED URL HERE>`

![Data analysis](assets/analysis.png)

## ✨ Features

| | |
|---|---|
| 🎨 **4 switchable themes** | Aurora, Sunset, Emerald (dark) and Daylight (light). Pick one in the sidebar; the page *and* every chart recolour. |
| 📊 **Dashboard** | KPI cards, outcome donut, distribution explorer, attendance-vs-score bubble chart, correlation heatmap, filterable student table with CSV download. |
| 🔮 **Live prediction** | Sliders update the result instantly: pass probability gauge, risk level, one-click presets (Struggling / Average / High achiever). |
| 🧠 **Explainable** | A "what is driving this prediction?" chart, "how could this student improve?" what-if suggestions, a realistic path to passing, and a warning when inputs fall outside the training data. |
| 📁 **Batch prediction** | Upload a CSV of students, get predictions and risk levels for all of them, download the results. Bad rows are skipped and reported. |
| 🏋️ **Bring your own data** | Train on your own CSV from the sidebar (needs `Study_Hours`, `Attendance`, `Previous_Score`, `Result`). |
| 🧪 **Trustworthy evaluation** | Three models compared with repeated cross-validation, final check on unseen students, plus precision, recall, F1, ROC-AUC, confusion matrix and a majority-class baseline. |

## Technologies Used
Python · NumPy · Pandas · Scikit-learn · Streamlit · Matplotlib · Git/GitHub

## Project Structure
```
├── app.py              # Streamlit app (Dashboard, Predict, Model insights, Batch, About)
├── model.py            # Cleaning, validation, model selection, prediction, explanations, batch
├── charts.py           # Theme-aware Matplotlib charts
├── themes.py           # Colour palettes + the CSS that skins the app
├── analysis.py         # Pandas/NumPy analysis script (+ assets/analysis.png)
├── generate_data.py    # Synthetic dataset generator (--rows, --seed)
├── data.csv            # Dataset (300 students)
├── tests/test_model.py # 18 tests: data, model, predictions, batch, themes
├── .streamlit/config.toml
├── requirements.txt / requirements-dev.txt
└── assets/             # Generated charts
```

## Installation
```bash
git clone https://github.com/PranavNayee/student-performance-predictor.git
cd student-performance-predictor
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run Locally
```bash
streamlit run app.py                 # web app
python analysis.py [ThemeName]       # console analysis + chart (works from any folder)
python generate_data.py --rows 300   # regenerate data.csv (--rows 60 gives the original small set)
pip install -r requirements-dev.txt && pytest -q    # run the tests
```

## How the ML Works
1. **Clean:** labels are normalised (`" pass "` → `Pass`), duplicates and invalid rows dropped, impossible values (e.g. attendance 250%) and gaps filled with the column median. Unusable data raises a clear error.
2. **Split:** 75% train / 25% test, stratified, fixed seed.
3. **Compare:** Logistic Regression, Random Forest and Gradient Boosting are scored with 5-fold × 3-repeat cross-validation **on the training data only**. If a simpler model is within one point of the best, the simpler one is chosen.
4. **Evaluate:** the winner is tested once on the held-out students.
5. **Predict:** the model outputs a pass probability; ≥ 50% → **Pass**. Inputs are validated (range, type, NaN).
6. **Explain:** each factor is swapped for the dataset average to measure how much it moved the prediction (works for any model type).

**Why Logistic Regression?** On this dataset it wins the cross-validated comparison, is fast, resists overfitting and is easy to interpret. The app re-runs the comparison automatically, so if you train on your own data a different model may be selected.

### Honest limitations
* The bundled data is **synthetic** (a rule plus random noise). It demonstrates the workflow; it is not evidence about real students.
* With ~75 test students, accuracy can shift a few points with a different split. That is why cross-validation and a baseline are shown.
* Predictions are statistical estimates for starting a supportive conversation, not for decisions about a person.

## Deployment (Streamlit Community Cloud)
1. Push this repo to a public GitHub repository.
2. Go to https://share.streamlit.io → **New app** → select the repo, branch `main`, main file `app.py`.
3. Deploy, then paste the live URL at the top of this README.

## Adding your own theme
Open `themes.py`, copy one entry in `THEMES`, change the colours, and it appears in the sidebar. `tests/test_model.py` automatically checks that text and buttons stay readable (contrast) for every theme.
