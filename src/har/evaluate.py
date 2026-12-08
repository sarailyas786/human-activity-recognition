"""Evaluation helpers: metrics, confusion matrix, model comparison, plots."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts to files, no pop-up window needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def figures_dir(cfg: dict) -> Path:
    """Return the folder for saved charts (cfg["paths"]["figures"], default reports/figures)."""
    folder = Path(cfg.get("paths", {}).get("figures", "reports/figures"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def evaluate_model(model, X_test, y_test, labels: list[str] | None = None) -> dict:
    """Score a fitted model: accuracy, macro F1, per-class precision/recall/F1, confusion matrix.

    `labels` are the class names in the order of the encoded classes 0..n-1
    (use `list(encoder.classes_)`). Everything returned is plain Python so it can go to JSON.
    """
    y_true = np.asarray(y_test)
    y_pred = np.asarray(model.predict(X_test))
    classes = np.arange(len(labels)) if labels is not None else np.unique(y_true)
    names = list(labels) if labels is not None else [str(c) for c in classes]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(names)
    }
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "labels": names,
    }


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """Build a comparison table (one row per model), best macro F1 first."""
    rows = {
        name: {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"]} for name, r in results.items()
    }
    return pd.DataFrame(rows).T.sort_values("macro_f1", ascending=False).round(4)


def top_confusions(result: dict, n: int = 3) -> pd.DataFrame:
    """Return the n most frequent mistakes as (true activity, predicted activity, count)."""
    cm = np.array(result["confusion_matrix"])
    labels = result["labels"]
    rows = [
        (labels[i], labels[j], int(cm[i, j]))
        for i in range(len(labels))
        for j in range(len(labels))
        if i != j and cm[i, j] > 0
    ]
    table = pd.DataFrame(rows, columns=["true", "predicted", "count"])
    return table.sort_values("count", ascending=False).head(n).reset_index(drop=True)


def plot_confusion_matrix(result: dict, path: str | Path, normalize: bool = True) -> None:
    """Save the confusion matrix as a PNG (rows = true activity, columns = predicted)."""
    cm = np.array(result["confusion_matrix"], dtype=float)
    labels = result["labels"]
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(shown, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    ax.set_title("Confusion matrix" + (" (row %)" if normalize else " (counts)"))
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            colour = "white" if shown[i, j] > shown.max() / 2 else "black"
            ax.text(j, i, text, ha="center", va="center", color=colour)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_model_comparison(table: pd.DataFrame, path: str | Path) -> None:
    """Save a grouped bar chart of accuracy and macro F1 for every model."""
    ax = table[["accuracy", "macro_f1"]].plot.bar(figsize=(7, 4), rot=0)
    ax.set_ylim(max(0.0, table.to_numpy().min() - 0.05), 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison")
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)


def plot_per_class_f1(result: dict, path: str | Path) -> None:
    """Save a bar chart with the F1 score of each activity."""
    names = list(result["per_class"])
    scores = [result["per_class"][n]["f1"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, scores, color="steelblue")
    ax.set_ylim(max(0.0, min(scores) - 0.05), 1.0)
    ax.set_ylabel("F1 score")
    ax.set_title("F1 score per activity")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_results(results: dict[str, dict], path: str | Path) -> None:
    """Write all model results to a JSON file (the dashboard reads it)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2))


def load_results(path: str | Path) -> dict[str, dict]:
    """Read results written by save_results (empty dict if the file is missing)."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}
