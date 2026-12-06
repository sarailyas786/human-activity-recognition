import numpy as np
import pandas as pd

from har.preprocess import clean, outlier_summary, preprocess

CFG = {
    "seed": 42,
    "data": {
        "test_size": 0.3,
        "outlier_iqr_factor": 1.5,
        "outlier_zscore": 3.0,
        "min_variance": 1e-4,
        "max_corr": 0.95,
    },
}


def _toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
    X["f"] = X["a"] * 2  # perfectly correlated with a
    y = pd.Series(rng.choice(["walk", "sit"], size=200))
    subjects = pd.Series(np.repeat(np.arange(10), 20))
    return X, y, subjects


def test_clean_removes_duplicates_and_missing():
    X, y, s = _toy()
    X.loc[0, "a"] = np.nan
    X = pd.concat([X, X.iloc[[5]]], ignore_index=True)
    y = pd.concat([y, y.iloc[[5]]], ignore_index=True)
    s = pd.concat([s, s.iloc[[5]]], ignore_index=True)
    Xc, yc, sc = clean(X, y, s)
    assert len(Xc) == 200 and Xc.isna().sum().sum() == 0
    assert len(yc) == len(sc) == 200


def test_outlier_summary_shape():
    X, _, _ = _toy()
    out = outlier_summary(X, CFG)
    assert list(out.columns) == ["iqr_outliers", "zscore_outliers"]
    assert len(out) == X.shape[1]


def test_preprocess_three_way_split():
    X, y, s = _toy()
    cfg = {**CFG, "data": {**CFG["data"], "test_size": 0.2, "val_size": 0.2}}
    d = preprocess(X, y, s, cfg)
    assert "f" not in d["X_train"].columns
    assert list(d["X_train"].columns) == list(d["X_val"].columns) == list(d["X_test"].columns)
    assert abs(d["X_train"].mean().mean()) < 1e-6
    total = len(d["y_train"]) + len(d["y_val"]) + len(d["y_test"])
    assert total == len(X)
    assert set(d["encoder"].classes_) == {"sit", "walk"}
