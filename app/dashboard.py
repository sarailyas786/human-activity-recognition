"""Streamlit dashboard: dataset overview, EDA, model results, confusion matrix, live demo.

Run from the repo root:  uv run streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import yaml
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.data import load_dataset  # noqa: E402
from har.evaluate import (  # noqa: E402
    compare_models,
    figures_dir,
    load_results,
    top_confusions,
)
from har.preprocess import clean, preprocess  # noqa: E402

CONFIG_FILE = ROOT / "configs" / "default.yaml"


@st.cache_data
def load_config() -> dict:
    """Read the shared project config and make the data folder absolute."""
    cfg = yaml.safe_load(CONFIG_FILE.read_text())
    cfg["data"]["dir"] = str(ROOT / cfg["data"]["dir"])
    return cfg


@st.cache_data
def load_all() -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """Load, clean and preprocess the dataset once (cached between clicks)."""
    cfg = load_config()
    X, y, subjects = load_dataset(cfg)
    Xc, yc, sc = clean(X, y, subjects)
    return Xc, yc, sc, preprocess(X, y, subjects, cfg)


@st.cache_resource
def load_model(_data: dict):
    """Load the saved model if it exists, otherwise train a quick Random Forest."""
    cfg = load_config()
    saved = ROOT / "models" / "baseline_model.joblib"
    if saved.exists():
        return joblib.load(saved)["model"]
    model = RandomForestClassifier(
        n_estimators=cfg["model"]["n_estimators"], random_state=cfg["seed"], n_jobs=-1
    )
    return model.fit(_data["X_train"], _data["y_train"])


def show_overview(X: pd.DataFrame, y: pd.Series, subjects: pd.Series) -> None:
    """Dataset overview: key numbers and class balance."""
    st.header("Dataset overview")
    a, b, c = st.columns(3)
    a.metric("Windows", f"{len(X):,}")
    b.metric("Features", X.shape[1])
    c.metric("Subjects", subjects.nunique())
    counts = y.value_counts().rename_axis("activity").reset_index(name="windows")
    st.plotly_chart(px.bar(counts, x="activity", y="windows", title="Windows per activity"))


def show_eda(X: pd.DataFrame, y: pd.Series, cfg: dict) -> None:
    """EDA: one interactive chart plus the figures saved by the EDA notebook."""
    st.header("Exploratory data analysis")
    feature = st.selectbox("Pick a feature", list(X.columns[:60]))
    frame = pd.DataFrame({"value": X[feature], "activity": y})
    chart = px.histogram(frame, x="value", color="activity", barmode="overlay", opacity=0.6)
    st.plotly_chart(chart)
    for path in sorted(figures_dir(cfg).glob("eda_*.png")):
        st.image(str(path), caption=path.stem.replace("_", " "))


def show_results(cfg: dict) -> None:
    """Model comparison table and confusion matrix from reports/model_results.json."""
    st.header("Model results")
    results = load_results(ROOT / "reports" / "model_results.json")
    if not results:
        st.info("No results yet. Run the evaluation notebook to create reports/model_results.json.")
        return
    table = compare_models(results)
    st.dataframe(table)
    best = table.index[0]
    st.subheader(f"Confusion matrix of the best model: {best}")
    matrix = pd.DataFrame(
        results[best]["confusion_matrix"],
        index=results[best]["labels"],
        columns=results[best]["labels"],
    )
    st.plotly_chart(px.imshow(matrix, text_auto=True, color_continuous_scale="Blues"))
    st.subheader("Per-activity scores")
    st.dataframe(pd.DataFrame(results[best]["per_class"]).T.round(3))
    st.session_state["best_result"] = results[best]


def show_demo(data: dict, model) -> None:
    """Live demo: choose a test window and see the predicted activity with confidence."""
    st.header("Live prediction demo")
    labels = list(data["encoder"].classes_)
    index = st.number_input("Test window number", 0, len(data["y_test"]) - 1, 0)
    row = data["X_test"].iloc[[int(index)]]
    probabilities = model.predict_proba(row)[0]
    predicted = int(probabilities.argmax())
    actual = int(data["y_test"][int(index)])
    st.metric("Predicted activity", labels[predicted], f"confidence {probabilities[predicted]:.0%}")
    st.write(f"True activity: **{labels[actual]}**", "correct" if predicted == actual else "wrong")
    chart = pd.DataFrame({"activity": labels, "probability": probabilities})
    st.plotly_chart(px.bar(chart, x="activity", y="probability", range_y=[0, 1]))


def show_insights() -> None:
    """Short business insights panel."""
    st.header("Business insights")
    result = st.session_state.get("best_result")
    if result:
        worst = top_confusions(result, n=1)
        if len(worst):
            st.write(
                f"Most frequent mistake: **{worst.loc[0, 'true']}** predicted as "
                f"**{worst.loc[0, 'predicted']}** ({worst.loc[0, 'count']} windows)."
            )
    st.markdown(
        "- Add features or a second sensor position for activities that get confused.\n"
        "- Use a confidence threshold before raising health alerts.\n"
        "- Collect data from more varied people (for example elderly users).\n"
        "- Retrain regularly as phones and sensors change."
    )


def main() -> None:
    """Build the page."""
    st.set_page_config(page_title="Human Activity Recognition", layout="wide")
    st.title("Human Activity Recognition from smartphone sensors")
    cfg = load_config()
    X, y, subjects, data = load_all()
    model = load_model(data)
    section = st.sidebar.radio(
        "Section", ["Overview", "EDA", "Model results", "Live demo", "Insights"]
    )
    if section == "Overview":
        show_overview(X, y, subjects)
    elif section == "EDA":
        show_eda(X, y, cfg)
    elif section == "Model results":
        show_results(cfg)
    elif section == "Live demo":
        show_demo(data, model)
    else:
        show_results(cfg)
        show_insights()


main()
