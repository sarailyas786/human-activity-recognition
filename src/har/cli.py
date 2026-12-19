"""Training session by Muhammad Abubakar, CMS 526131."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from .data import load_dataset
from .features import extract_features, read_windows
from .models import tune_model
from .preprocess import clean, split_data


def settings(folder: Path = Path("configs")) -> dict:
    """Keep Sara's shared settings intact and add the experiment settings."""
    return {
        **yaml.safe_load((folder / "default.yaml").read_text()),
        **yaml.safe_load((folder / "modeling.yaml").read_text()),
    }


def prepare(cfg: dict) -> tuple:
    """Align sensor rows, person IDs and labels before creating the three splits."""
    original, labels, people = load_dataset(cfg)
    # Sara's clean resets row numbers. Save the mask first to keep signals aligned.
    if original.isna().any().any():
        raise ValueError("Review missing UCI rows before matching signals.")
    keep = ~original.duplicated()
    _, y, subjects = clean(original, labels, people)
    tr, va, te = split_data(y, subjects, cfg)
    groups = subjects.to_numpy()
    for a, b in ((tr, va), (tr, te), (va, te)):
        if set(groups[a]) & set(groups[b]):
            raise ValueError("A subject occurs in more than one split.")
    encoder = LabelEncoder().fit(y.iloc[tr])
    # The 561 existing columns identify duplicates only. We learn from our own features.
    X = extract_features(read_windows(cfg)[keep.to_numpy()], cfg)
    return X, encoder.transform(y), groups, encoder, tr, va, te


def train(cfg: dict) -> dict:
    """Choose by validation macro F1, then report the held-out test scores."""
    from .evaluate import evaluate_model, plot_confusion_matrix, plot_model_comparison

    X, y, g, enc, tr, va, te = prepare(cfg)
    labels = enc.classes_.tolist()
    record = {"features": X.shape[1], "splits": {}, "models": {}}
    for split, idx in zip(("train", "validation", "test"), (tr, va, te), strict=True):
        record["splits"][split] = {"rows": len(idx), "people": sorted(set(g[idx].tolist()))}
    print(record, flush=True)
    output, figures, bundle = [Path(cfg["paths"][k]) for k in ("output", "figures", "bundle")]
    for folder in (output, figures, bundle.parent):
        folder.mkdir(parents=True, exist_ok=True)
    fitted = {}
    for name in cfg["grid"]:
        print("Tuning", name, flush=True)
        model, stats = tune_model(X.iloc[tr], y[tr], cfg, g[tr], name)
        fitted[name] = model
        stats["validation"] = evaluate_model(model, X.iloc[va], y[va], labels)
        record["models"][name] = stats
        print(stats["params"], stats["validation"]["macro_f1"], flush=True)
    # Freeze the decision BEFORE looking at test performance.
    winner = max(fitted, key=lambda n: record["models"][n]["validation"]["macro_f1"])
    record["winner"] = winner
    for name, model in fitted.items():
        record["models"][name]["test"] = evaluate_model(model, X.iloc[te], y[te], labels)
    results = record["models"]
    table = pd.DataFrame(
        {n: {k: s["test"][k] for k in ("accuracy", "macro_f1")} for n, s in results.items()}
    ).T
    print(winner, table, flush=True)
    (output / "results.json").write_text(json.dumps(record, indent=2))
    table.to_csv(output / "comparison.csv")
    forest = fitted["Random Forest"]["classifier"]
    importance = pd.Series(forest.feature_importances_, index=X.columns).sort_values(
        ascending=False
    )
    importance.to_csv(output / "importance.csv", header=["importance"])
    plot_confusion_matrix(results[winner]["test"], figures / "model_matrix.png", normalize=False)
    plot_model_comparison(table, figures / "model_comparison.png")
    # Store the SAME input columns for the demo. Sara's scaled table has a different shape.
    joblib.dump(
        {
            "model": fitted[winner],
            "encoder": enc,
            "X_test": X.iloc[te],
            "y_test": y[te],
            "results": record,
        },
        bundle,
        compress=3,
    )
    return record


def main() -> None:
    """Run from the project root with python -m har train."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train"])
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(settings(args.config_dir))
