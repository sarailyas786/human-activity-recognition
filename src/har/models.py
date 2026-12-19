"""Subject-aware model selection by Muhammad Abubakar, CMS 526131."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build(cfg: dict, name: str) -> Pipeline:
    """Create an unfitted classifier with fold-specific scaling."""
    choices = {
        "Random Forest": RandomForestClassifier(
            n_estimators=cfg["model"]["n_estimators"], random_state=cfg["seed"]
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=cfg["iterations"], random_state=cfg["seed"]
        ),
        "SVM": SVC(kernel="rbf"),
        "KNN": KNeighborsClassifier(),
    }
    # Scaling inside the pipeline prevents validation people influencing the means.
    # Trees use thresholds, so they can work directly on the original measurements.
    scale = "passthrough" if name == "Random Forest" else StandardScaler()
    return Pipeline([("scale", scale), ("classifier", choices[name])])


def train_model(
    X_train: pd.DataFrame, y_train: np.ndarray, cfg: dict, name: str = "Random Forest"
) -> Pipeline:
    """Train a simple baseline without tuning."""
    return build(cfg, name).fit(X_train, y_train)


def tune_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cfg: dict,
    groups: np.ndarray,
    name: str = "Random Forest",
) -> tuple[Pipeline, dict]:
    """Try each setting on held-out people and refit the winner on all training rows."""
    grid = {"classifier__" + k: v for k, v in cfg["grid"][name].items()}
    # One person contributes many similar windows. Keep all of them in the same fold.
    search = GridSearchCV(
        build(cfg, name),
        grid,
        cv=GroupKFold(cfg["folds"]),
        scoring="f1_macro",
        n_jobs=cfg["jobs"],
        error_score="raise",
    )
    search.fit(X_train, y_train, groups=groups)
    return search.best_estimator_, {
        "params": search.best_params_,
        "cv_f1": float(search.best_score_),
        "trials": list(
            zip(
                search.cv_results_["params"],
                search.cv_results_["mean_test_score"].tolist(),
                strict=True,
            )
        ),
    }
