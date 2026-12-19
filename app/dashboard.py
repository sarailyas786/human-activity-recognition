"""Interactive Streamlit dashboard: every chart reacts to the controls next to it.

Run from the repo root:  uv run streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from har.data import load_dataset  # noqa: E402
from har.evaluate import evaluate_model, load_results, top_confusions  # noqa: E402
from har.preprocess import clean, preprocess  # noqa: E402

CONFIG_FILE = ROOT / "configs" / "default.yaml"
SECTIONS = ["Overview", "Explorer", "Models", "Live demo"]
PANELS = ["Distribution", "Correlation", "Scatter", "PCA map", "Raw signal", "Subjects"]
SENSORS = {
    "body_acc": "Body acceleration",
    "body_gyro": "Body gyroscope",
    "total_acc": "Total acceleration",
}
BAR_KINDS = ["Bar", "Horizontal bar", "Line", "Area"]


def short(name: str) -> str:
    """Drop the numeric prefix of a feature name (0_tBodyAcc-mean()-X -> tBodyAcc-mean()-X)."""
    return name.split("_", 1)[1] if "_" in name else name


def draw(frame: pd.DataFrame, x: str, y: str, kind: str, color: str | None = None):
    """Draw the same table as a bar, horizontal bar, line, area, pie or radar chart."""
    if kind == "Horizontal bar":
        return px.bar(frame, x=y, y=x, color=color, orientation="h")
    if kind == "Line":
        return px.line(frame, x=x, y=y, color=color, markers=True)
    if kind == "Area":
        return px.area(frame, x=x, y=y, color=color)
    if kind == "Pie":
        return px.pie(frame, names=x, values=y)
    if kind == "Radar":
        return px.line_polar(frame, r=y, theta=x, color=color, line_close=True)
    return px.bar(frame, x=x, y=y, color=color, barmode="group")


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


@st.cache_data
def load_signal_labels() -> tuple[np.ndarray, dict]:
    """Activity code of every raw training window, and the code -> name table."""
    base = Path(load_config()["data"]["dir"])
    codes = pd.read_csv(base / "train" / "y_train.txt", header=None)[0].to_numpy()
    table = pd.read_csv(base / "activity_labels.txt", sep=r"\s+", header=None)
    return codes, table.set_index(0)[1].to_dict()


@st.cache_data
def load_signal_group(group: str) -> dict[str, np.ndarray]:
    """Read the x, y, z raw signals (windows x 128 readings) of one sensor group."""
    folder = Path(load_config()["data"]["dir"]) / "train" / "Inertial Signals"
    return {
        axis: pd.read_csv(folder / f"{group}_{axis}_train.txt", sep=r"\s+", header=None).to_numpy()
        for axis in "xyz"
    }


@st.cache_data
def pca_points(_X: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Project all features to 3 dimensions with PCA (the 2D map uses the first two)."""
    scaled = StandardScaler().fit_transform(_X)
    points = PCA(n_components=3, random_state=seed).fit_transform(scaled)
    return pd.DataFrame(points, columns=["PC1", "PC2", "PC3"], index=_X.index)


@st.cache_data(show_spinner="Training model...")
def train_and_score(_data: dict, kind: str, settings: tuple, seed: int) -> dict:
    """Train one model with the chosen settings and return its test-set evaluation."""
    if kind == "Random Forest":
        trees, depth = settings
        model = RandomForestClassifier(
            n_estimators=trees, max_depth=depth or None, random_state=seed, n_jobs=-1
        )
    elif kind == "Logistic Regression":
        model = LogisticRegression(C=settings[0], max_iter=300, random_state=seed)
    else:
        model = KNeighborsClassifier(n_neighbors=settings[0])
    model.fit(_data["X_train"], _data["y_train"])
    labels = list(_data["encoder"].classes_)
    return evaluate_model(model, _data["X_test"], _data["y_test"], labels)


# ---------------------------------------------------------------- Overview
def show_overview(X: pd.DataFrame, y: pd.Series, subjects: pd.Series) -> None:
    """Dataset overview: pick activities, grouping and chart type."""
    st.header("Dataset overview")
    activities = sorted(y.unique())
    chosen = st.multiselect("Activities", activities, default=activities, key="ov_acts")
    mask = y.isin(chosen)
    a, b, c = st.columns(3)
    a.metric("Windows", f"{int(mask.sum()):,}")
    b.metric("Features", X.shape[1])
    c.metric("Subjects", subjects[mask].nunique())

    left, right = st.columns(2)
    group = left.radio(
        "Group by", ["Activity", "Subject", "Subject and activity"], horizontal=True, key="ov_group"
    )
    percent = right.checkbox("Show percentages", key="ov_percent")
    kinds = ["Bar", "Horizontal bar", "Pie", "Line", "Area"]
    if group == "Subject and activity":
        kinds = BAR_KINDS
    kind = st.radio("Chart type", kinds, horizontal=True, key=f"ov_kind_{group}")

    frame = pd.DataFrame({"activity": y[mask], "subject": subjects[mask]})
    keys = {"Activity": ["activity"], "Subject": ["subject"]}.get(group, ["subject", "activity"])
    counts = frame.groupby(keys).size().reset_index(name="windows")
    if percent:
        counts["windows"] = counts["windows"] / counts["windows"].sum() * 100
    color = "activity" if group != "Subject" else None
    st.plotly_chart(draw(counts, keys[0], "windows", kind, color), key="ov_chart")


# ---------------------------------------------------------------- Explorer panels
def panel_distribution(X: pd.DataFrame, y: pd.Series, p: str) -> None:
    """Distribution of any feature, as histogram, box, violin or cumulative curve."""
    feature = st.selectbox("Feature", list(X.columns), format_func=short, key=f"{p}_feat")
    activities = sorted(y.unique())
    chosen = st.multiselect("Activities", activities, default=activities, key=f"{p}_acts")
    kind = st.radio(
        "Chart type",
        ["Histogram", "Box plot", "Violin plot", "Cumulative"],
        horizontal=True,
        key=f"{p}_kind",
    )
    frame = pd.DataFrame({"value": X[feature], "activity": y})
    frame = frame[frame["activity"].isin(chosen)]
    if kind == "Histogram":
        bins = st.slider("Bins", 10, 100, 40, key=f"{p}_bins")
        percent = st.checkbox("Show percentages", key=f"{p}_pct")
        fig = px.histogram(
            frame,
            x="value",
            color="activity",
            barmode="overlay",
            opacity=0.6,
            nbins=bins,
            histnorm="percent" if percent else None,
        )
    elif kind == "Box plot":
        fig = px.box(frame, x="activity", y="value", color="activity")
    elif kind == "Violin plot":
        fig = px.violin(frame, x="activity", y="value", color="activity", box=True)
    else:
        fig = px.ecdf(frame, x="value", color="activity")
    st.plotly_chart(fig, key=f"{p}_chart")


def panel_correlation(X: pd.DataFrame, p: str) -> None:
    """Correlation heatmap of the features you pick."""
    defaults = [c for c in X.columns if short(c).startswith("tBodyAcc-mean()")]
    defaults += [c for c in X.columns if short(c).startswith("tBodyGyro-std()")]
    chosen = st.multiselect(
        "Features (2 or more)", list(X.columns), default=defaults, format_func=short, key=f"{p}_f"
    )
    method = st.radio("Method", ["pearson", "spearman"], horizontal=True, key=f"{p}_method")
    if len(chosen) < 2:
        st.info("Pick at least two features.")
        return
    corr = X[chosen].corr(method=method)
    corr.index = [short(c) for c in corr.index]
    corr.columns = [short(c) for c in corr.columns]
    st.plotly_chart(
        px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1), key=f"{p}_chart"
    )


def panel_scatter(X: pd.DataFrame, y: pd.Series, subjects: pd.Series, seed: int, p: str) -> None:
    """Scatter plot of two features."""
    names = list(X.columns)
    a, b = st.columns(2)
    x_name = a.selectbox("X axis", names, index=1, format_func=short, key=f"{p}_x")
    y_name = b.selectbox("Y axis", names, index=41, format_func=short, key=f"{p}_y")
    size = st.slider("Number of windows", 200, len(X), 1500, step=100, key=f"{p}_n")
    colour = st.radio("Colour by", ["activity", "subject"], horizontal=True, key=f"{p}_c")
    sample = X[[x_name, y_name]].sample(size, random_state=seed)
    frame = pd.DataFrame(
        {
            short(x_name): sample[x_name],
            short(y_name): sample[y_name],
            "activity": y[sample.index],
            "subject": subjects[sample.index].astype(str),
        }
    )
    fig = px.scatter(frame, x=short(x_name), y=short(y_name), color=colour, opacity=0.6)
    st.plotly_chart(fig, key=f"{p}_chart")


def panel_pca(X: pd.DataFrame, y: pd.Series, subjects: pd.Series, seed: int, p: str) -> None:
    """PCA map of all 561 features in 2D or 3D."""
    a, b = st.columns(2)
    dims = a.radio("Dimensions", ["2D", "3D"], horizontal=True, key=f"{p}_dim")
    colour = b.radio("Colour by", ["activity", "subject"], horizontal=True, key=f"{p}_col")
    frame = pca_points(X, seed).assign(activity=y, subject=subjects.astype(str))
    if dims == "3D":
        fig = px.scatter_3d(frame, x="PC1", y="PC2", z="PC3", color=colour, opacity=0.6)
    else:
        fig = px.scatter(frame, x="PC1", y="PC2", color=colour, opacity=0.6)
    st.plotly_chart(fig, key=f"{p}_chart")


def panel_signal(p: str) -> None:
    """Raw sensor signal of one window."""
    codes, names = load_signal_labels()
    a, b = st.columns(2)
    group = a.selectbox("Sensor", list(SENSORS), format_func=SENSORS.get, key=f"{p}_sensor")
    activity = b.selectbox("Activity", list(names.values()), key=f"{p}_act")
    code = next(k for k, v in names.items() if v == activity)
    rows = np.flatnonzero(codes == code)
    number = st.slider("Window number", 1, len(rows), 1, key=f"{p}_win")
    view = st.radio("Show", ["X, Y, Z", "Magnitude"], horizontal=True, key=f"{p}_view")
    signal = load_signal_group(group)
    row = rows[number - 1]
    values = {axis.upper(): signal[axis][row] for axis in "xyz"}
    frame = pd.DataFrame(values)
    frame.insert(0, "seconds", np.arange(len(frame)) / 50)
    if view == "Magnitude":
        magnitude = np.sqrt((frame[["X", "Y", "Z"]] ** 2).sum(axis=1))
        frame = pd.DataFrame({"seconds": frame["seconds"], "magnitude": magnitude})
        fig = px.line(frame, x="seconds", y="magnitude")
    else:
        fig = px.line(frame, x="seconds", y=["X", "Y", "Z"])
    st.plotly_chart(fig, key=f"{p}_chart")


def panel_subjects(X: pd.DataFrame, y: pd.Series, subjects: pd.Series, p: str) -> None:
    """How one feature differs from person to person for one activity."""
    a, b = st.columns(2)
    feature = a.selectbox("Feature", list(X.columns), index=200, format_func=short, key=f"{p}_sf")
    activity = b.selectbox("Activity", sorted(y.unique()), key=f"{p}_sa")
    options = ["Box plot", "Average (bar)", "Average (line)"]
    kind = st.radio("Chart type", options, horizontal=True, key=f"{p}_sk")
    frame = pd.DataFrame({"subject": subjects, "value": X[feature], "activity": y})
    frame = frame[frame["activity"] == activity]
    if kind == "Box plot":
        fig = px.box(frame, x="subject", y="value")
    else:
        mean = frame.groupby("subject")["value"].mean().reset_index()
        fig = draw(mean, "subject", "value", "Bar" if "bar" in kind else "Line")
    st.plotly_chart(fig, key=f"{p}_chart")


def show_panel(position: str, default: str, X, y, subjects, seed: int) -> None:
    """One explorer panel: choose which chart goes in this position, then its controls."""
    kind = st.selectbox("Chart", PANELS, index=PANELS.index(default), key=f"{position}_panel")
    if kind == "Distribution":
        panel_distribution(X, y, position)
    elif kind == "Correlation":
        panel_correlation(X, position)
    elif kind == "Scatter":
        panel_scatter(X, y, subjects, seed, position)
    elif kind == "PCA map":
        panel_pca(X, y, subjects, seed, position)
    elif kind == "Raw signal":
        panel_signal(position)
    else:
        panel_subjects(X, y, subjects, position)


def show_explorer(X, y, subjects, cfg: dict) -> None:
    """Explorer: one or two panels, each can show any chart."""
    st.header("Explorer")
    two = st.checkbox("Compare two charts side by side", value=True, key="ex_two")
    if two:
        left, right = st.columns(2)
        with left:
            show_panel("left", "Distribution", X, y, subjects, cfg["seed"])
        with right:
            show_panel("right", "PCA map", X, y, subjects, cfg["seed"])
    else:
        show_panel("left", "Distribution", X, y, subjects, cfg["seed"])


# ---------------------------------------------------------------- Models
def model_controls(kind: str, cfg: dict) -> tuple[str, tuple]:
    """Sliders for the chosen model; returns its name and settings."""
    if kind == "Random Forest":
        trees = st.slider("Number of trees", 10, 500, cfg["model"]["n_estimators"], step=10)
        depth = st.slider("Max depth (0 = unlimited)", 0, 40, 0)
        return f"Random Forest (trees={trees}, depth={depth or 'none'})", (trees, depth)
    if kind == "Logistic Regression":
        c = st.select_slider("C (regularisation strength)", [0.01, 0.1, 1.0, 10.0, 100.0], 1.0)
        return f"Logistic Regression (C={c})", (c,)
    k = st.slider("Number of neighbours (k)", 1, 25, 5)
    return f"KNN (k={k})", (k,)


def show_models(data: dict, cfg: dict) -> None:
    """Train models live with your settings and compare them with earlier runs."""
    st.header("Models")
    runs = st.session_state.setdefault("runs", {})
    for name, saved in load_results(ROOT / "reports" / "model_results.json").items():
        runs.setdefault(f"{name} (notebook)", saved)

    left, right = st.columns([1, 2])
    with left:
        kind = st.selectbox("Model", ["Random Forest", "Logistic Regression", "KNN"])
        label, settings = model_controls(kind, cfg)
    runs[label] = train_and_score(data, kind, settings, cfg["seed"])

    with right:
        names = st.multiselect("Compare runs", list(runs), default=list(runs), key="md_runs")
        metrics = st.multiselect(
            "Metrics", ["accuracy", "macro_f1"], default=["accuracy", "macro_f1"], key="md_metrics"
        )
        kinds = ["Bar", "Horizontal bar", "Line", "Radar"]
        kind_chart = st.radio("Chart type", kinds, horizontal=True, key="md_cmp")
        rows = [
            {"model": name, "metric": m, "score": runs[name][m]} for name in names for m in metrics
        ]
        if rows:
            fig = draw(pd.DataFrame(rows), "model", "score", kind_chart, "metric")
            st.plotly_chart(fig, key="md_chart")
        else:
            st.info("Pick at least one run and one metric.")

    st.subheader("Details")
    shown = st.selectbox("Run", list(runs), index=list(runs).index(label), key="md_shown")
    result = runs[shown]
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{result['accuracy']:.3f}")
    b.metric("Macro F1", f"{result['macro_f1']:.3f}")
    worst = top_confusions(result, n=1)
    if len(worst):
        pair = f"{worst.loc[0, 'true']} -> {worst.loc[0, 'predicted']}"
        c.metric("Most confused", pair, f"{worst.loc[0, 'count']} windows")

    cm_col, class_col = st.columns(2)
    with cm_col:
        percent = st.radio("Confusion matrix", ["Percent", "Counts"], horizontal=True, key="md_cm")
        matrix = pd.DataFrame(
            result["confusion_matrix"], index=result["labels"], columns=result["labels"]
        )
        if percent == "Percent":
            matrix = matrix.div(matrix.sum(axis=1).clip(lower=1), axis=0)
        fig = px.imshow(
            matrix,
            text_auto=".2f" if percent == "Percent" else True,
            color_continuous_scale="Blues",
            labels={"x": "Predicted", "y": "True"},
        )
        st.plotly_chart(fig, key="md_cm_chart")
    with class_col:
        scores_list = ["f1", "precision", "recall"]
        metric = st.radio("Per-activity score", scores_list, horizontal=True, key="md_pc")
        kinds_pc = ["Bar", "Horizontal bar", "Radar"]
        kind_pc = st.radio("Chart type", kinds_pc, horizontal=True, key="md_pc_kind")
        per_class = result["per_class"]
        scores = pd.DataFrame(
            {"activity": list(per_class), metric: [v[metric] for v in per_class.values()]}
        )
        st.plotly_chart(draw(scores, "activity", metric, kind_pc), key="md_pc_chart")


# ---------------------------------------------------------------- Live demo
def show_demo(data: dict, model) -> None:
    """Live demo: filter the test windows, pick one and see the prediction."""
    st.header("Live prediction demo")
    labels = list(data["encoder"].classes_)
    actual = np.asarray(data["y_test"]).astype(int)
    predicted = model.predict(data["X_test"]).astype(int)
    a, b, c = st.columns(3)
    activity = a.selectbox("True activity", ["All"] + labels, key="dm_act")
    only_wrong = b.checkbox("Only wrongly predicted windows", key="dm_wrong")
    kind = c.radio("Chart type", ["Bar", "Horizontal bar", "Pie"], horizontal=True, key="dm_kind")
    mask = np.ones(len(actual), dtype=bool)
    if activity != "All":
        mask &= actual == labels.index(activity)
    if only_wrong:
        mask &= actual != predicted
    options = np.flatnonzero(mask).tolist()
    accuracy = (actual == predicted).mean()
    st.caption(f"{len(options)} windows match. Overall test accuracy: {accuracy:.1%}")
    if not options:
        st.info("No window matches these filters.")
        return
    index = st.selectbox("Test window number", options, key="dm_win")
    probabilities = model.predict_proba(data["X_test"].iloc[[index]])[0]
    guess = int(probabilities.argmax())
    st.metric("Predicted activity", labels[guess], f"confidence {probabilities[guess]:.0%}")
    verdict = "correct" if guess == actual[index] else "wrong"
    st.write(f"True activity: **{labels[actual[index]]}**", verdict)
    chart = pd.DataFrame({"activity": labels, "probability": probabilities})
    st.plotly_chart(draw(chart, "activity", "probability", kind), key="dm_chart")


def main() -> None:
    """Build the page."""
    st.set_page_config(page_title="Human Activity Recognition", layout="wide")
    st.title("Human Activity Recognition from smartphone sensors")
    cfg = load_config()
    X, y, subjects, data = load_all()
    section = st.sidebar.radio("Section", SECTIONS)
    if section == "Overview":
        show_overview(X, y, subjects)
    elif section == "Explorer":
        show_explorer(X, y, subjects, cfg)
    elif section == "Models":
        show_models(data, cfg)
    else:
        show_demo(data, load_model(data))


main()
