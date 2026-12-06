"""Cleaning, outlier checks, encoding, selection, scaling and splitting."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler


def clean(
    X: pd.DataFrame, y: pd.Series, subjects: pd.Series
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Fix dtypes, fill missing values with the column median and drop duplicate rows."""
    X = X.apply(pd.to_numeric, errors="coerce").astype("float64")
    X = X.fillna(X.median())
    keep = ~X.duplicated()
    return (
        X[keep].reset_index(drop=True),
        y[keep].reset_index(drop=True),
        subjects[keep].reset_index(drop=True),
    )


def outlier_summary(X: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Count outliers per feature with the IQR rule and the Z-score rule."""
    k = cfg["data"]["outlier_iqr_factor"]
    z_limit = cfg["data"]["outlier_zscore"]
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    iqr_mask = (X < q1 - k * iqr) | (X > q3 + k * iqr)
    z_mask = ((X - X.mean()) / X.std()).abs() > z_limit
    return pd.DataFrame({"iqr_outliers": iqr_mask.sum(), "zscore_outliers": z_mask.sum()})


def plot_boxplots(X: pd.DataFrame, columns: list[str], path: str) -> None:
    """Save a boxplot of the chosen columns."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([X[c] for c in columns], tick_labels=columns)
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def select_features(X: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Drop near-constant features and one of every highly correlated pair."""
    X = X.loc[:, X.var() > cfg["data"]["min_variance"]]
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    drop = [c for c in upper.columns if (upper[c] > cfg["data"]["max_corr"]).any()]
    return X.drop(columns=drop)


def split_data(
    y: pd.Series, subjects: pd.Series, cfg: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return train, validation and test row positions.

    Stratified: every split keeps (almost) the same activity percentages.
    Grouped: one subject never appears in more than one split.
    """
    d, seed = cfg["data"], cfg["seed"]
    y_arr, groups = y.to_numpy(), subjects.to_numpy()
    all_idx = np.arange(len(y_arr))

    # 1) hold out the test set (kept untouched until the very end)
    n_test = round(1 / d["test_size"])
    splitter = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(splitter.split(all_idx, y_arr, groups))

    # 2) split what is left into train and validation
    val_share = d["val_size"] / (1 - d["test_size"])
    n_val = round(1 / val_share)
    splitter = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed)
    tr, va = next(splitter.split(rest_idx, y_arr[rest_idx], groups[rest_idx]))
    return rest_idx[tr], rest_idx[va], test_idx


def class_proportions(y: pd.Series, splits: dict[str, np.ndarray]) -> pd.DataFrame:
    """Percentage of each activity in every split (to prove proportions match)."""
    out = {name: y.iloc[idx].value_counts(normalize=True) * 100 for name, idx in splits.items()}
    return pd.DataFrame(out).round(1)


def preprocess(X: pd.DataFrame, y: pd.Series, subjects: pd.Series, cfg: dict) -> dict:
    """Clean, split (train/val/test), select features, encode and scale.

    Everything is learned on TRAIN only, then applied to validation and test.
    """
    X, y, subjects = clean(X, y, subjects)
    tr, va, te = split_data(y, subjects, cfg)

    X_train = select_features(X.iloc[tr], cfg)
    cols = X_train.columns
    X_val, X_test = X.iloc[va][cols], X.iloc[te][cols]

    # one-hot encode categorical columns if any (UCI HAR has none, kept for completeness)
    X_train = pd.get_dummies(X_train)
    X_val = pd.get_dummies(X_val).reindex(columns=X_train.columns, fill_value=0)
    X_test = pd.get_dummies(X_test).reindex(columns=X_train.columns, fill_value=0)

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y.iloc[tr])
    y_val = encoder.transform(y.iloc[va])
    y_test = encoder.transform(y.iloc[te])

    scaler = StandardScaler().fit(X_train)

    def scale(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(scaler.transform(frame), columns=frame.columns)

    return {
        "X_train": scale(X_train),
        "y_train": y_train,
        "X_val": scale(X_val),
        "y_val": y_val,
        "X_test": scale(X_test),
        "y_test": y_test,
        "encoder": encoder,
        "scaler": scaler,
        "proportions": class_proportions(y, {"train": tr, "val": va, "test": te}),
    }
