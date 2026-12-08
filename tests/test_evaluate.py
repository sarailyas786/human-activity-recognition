import numpy as np
from sklearn.linear_model import LogisticRegression

from har.evaluate import (
    compare_models,
    evaluate_model,
    figures_dir,
    load_results,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_per_class_f1,
    save_results,
    top_confusions,
)

LABELS = ["sit", "walk", "stand"]


def _fitted_model():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 3, size=150)
    X = rng.normal(size=(150, 4)) + y[:, None]  # classes are separable
    return LogisticRegression(max_iter=200).fit(X, y), X, y


def test_evaluate_model_keys_and_ranges():
    model, X, y = _fitted_model()
    result = evaluate_model(model, X, y, LABELS)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["macro_f1"] <= 1.0
    assert list(result["per_class"]) == LABELS
    assert np.array(result["confusion_matrix"]).sum() == len(y)


def test_compare_models_sorted_by_macro_f1():
    results = {
        "a": {"accuracy": 0.8, "macro_f1": 0.7},
        "b": {"accuracy": 0.9, "macro_f1": 0.85},
    }
    table = compare_models(results)
    assert list(table.index) == ["b", "a"]


def test_top_confusions_ignores_diagonal():
    result = {"labels": LABELS, "confusion_matrix": [[9, 3, 0], [0, 8, 1], [2, 0, 7]]}
    table = top_confusions(result, n=2)
    assert table.loc[0, "true"] == "sit" and table.loc[0, "predicted"] == "walk"
    assert (table["true"] != table["predicted"]).all()


def test_plots_and_json_are_saved(tmp_path):
    model, X, y = _fitted_model()
    result = evaluate_model(model, X, y, LABELS)
    plot_confusion_matrix(result, tmp_path / "cm.png")
    plot_per_class_f1(result, tmp_path / "f1.png")
    plot_model_comparison(compare_models({"m": result}), tmp_path / "cmp.png")
    save_results({"m": result}, tmp_path / "res.json")
    assert all((tmp_path / n).exists() for n in ["cm.png", "f1.png", "cmp.png", "res.json"])
    assert load_results(tmp_path / "res.json")["m"]["accuracy"] == result["accuracy"]
    assert load_results(tmp_path / "missing.json") == {}


def test_figures_dir_reads_config(tmp_path):
    folder = figures_dir({"paths": {"figures": str(tmp_path / "figs")}})
    assert folder.exists()
