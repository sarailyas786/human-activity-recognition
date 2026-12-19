"""Model checks, Muhammad Abubakar, CMS 526131."""

import numpy as np
import pandas as pd
import pytest

from har.cli import settings
from har.models import train_model, tune_model

groups = np.repeat(np.arange(6), 12)
y = np.arange(len(groups)) % 2
X = pd.DataFrame({"movement": y.astype(float), "noise": np.sin(np.arange(len(y)))})


@pytest.mark.parametrize("name", ["Random Forest", "SVM", "KNN", "Logistic Regression"])
def test_tuning(name: str) -> None:
    """All four models should recognize deliberately easy synthetic activities."""
    cfg = settings()
    cfg["model"]["n_estimators"] = 5
    cfg["jobs"] = 1
    model, info = tune_model(X, y, cfg, groups, name)
    assert info["cv_f1"] > 0.9 and len(info["trials"]) == 2
    assert np.array_equal(model.predict(X), y)


def test_too_few_people() -> None:
    """The grouped search must fail if only one person is available."""
    with pytest.raises(ValueError):
        tune_model(X, y, settings(), np.zeros_like(groups), "KNN")


def test_baseline() -> None:
    """Check that the baseline respects the configuration."""
    cfg = settings()
    cfg["model"]["n_estimators"] = 7
    assert len(train_model(X, y, cfg)["classifier"].estimators_) == 7
