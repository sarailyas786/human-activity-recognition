"""Small sensor checks, Muhammad Abubakar, CMS 526131."""

import numpy as np
import pytest

from har.features import extract_features, segment

CFG = {"window": {"size": 128, "overlap": 0.5}, "sensors": ["acc"], "sample_rate": 50}


def test_overlap() -> None:
    """Two consecutive windows should share exactly 64 samples."""
    x = np.arange(192 * 3).reshape(192, 3)
    w = segment(x, CFG)
    assert w.shape == (2, 128, 3)
    np.testing.assert_array_equal(w[0, 64:], w[1, :64])
    assert extract_features(x, CFG).shape == (2, 31)


def test_still() -> None:
    """A stationary signal should not invent a movement frequency."""
    df = extract_features(np.ones((2, 128, 3)), CFG)
    assert np.isfinite(df).all().all()
    assert df.loc[0, "acc_x_hz"] == df.loc[0, "acc_x_entropy"] == 0
    assert df.loc[0, "acc_sma"] == 3 and df.loc[0, "acc_x_energy"] == 128


def test_rhythm() -> None:
    """A wave with eight cycles in one window has a known frequency."""
    wave = np.sin(2 * np.pi * 8 * np.arange(128) / 128)
    row = extract_features(np.column_stack([wave, -wave, wave]), CFG).iloc[0]
    assert row.acc_x_hz == pytest.approx(8 * 50 / 128)
    assert row.acc_corr_xy == pytest.approx(-1)


def test_invalid() -> None:
    """Reject a window that has lost samples."""
    with pytest.raises(ValueError):
        extract_features(np.ones((1, 127, 3)), CFG)
