"""Sensor features by Muhammad Abubakar, CMS 526131."""

from pathlib import Path

import numpy as np
import pandas as pd


def segment(signal: np.ndarray, cfg: dict) -> np.ndarray:
    """Window one continuous recording from one person and one activity."""
    size = cfg["window"]["size"]
    overlap = cfg["window"]["overlap"]
    # With 50% overlap we advance 64 samples. Drop an incomplete tail.
    step = round(size * (1 - overlap))
    if not 0 <= overlap < 1 or step < 1 or size < 2 or len(signal) < size:
        raise ValueError("Check recording length, window size and overlap.")
    frames = np.lib.stride_tricks.sliding_window_view(signal, size, axis=0)
    return frames[::step].swapaxes(1, 2)


def read_windows(cfg: dict) -> np.ndarray:
    """Read the nine synchronized channels in the same row order as Sara's loader."""
    root = Path(cfg["data"]["dir"])
    parts = []
    for split in ("train", "test"):
        folder = root / split / "Inertial Signals"
        # Each text file has one row per window and 128 columns for time.
        axes = [
            np.loadtxt(folder / f"{sensor}_{axis}_{split}.txt")
            for sensor in cfg["sensors"]
            for axis in "xyz"
        ]
        parts.append(np.stack(axes, axis=-1))
    return np.concatenate(parts)


def extract_features(windows: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Convert raw samples or UCI windows to one numerical row per activity window."""
    x = np.asarray(windows, dtype=float)
    if x.ndim == 2:
        x = segment(x, cfg)
    # UCI already applied the overlap. A second sliding window would mix activities.
    size = cfg["window"]["size"]
    if x.ndim != 3 or x.shape[1:] != (size, 3 * len(cfg["sensors"])):
        raise ValueError("Expected (windows, samples, three axes per sensor).")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite signal. Check the sensor files.")
    cols = {}
    freq = np.fft.rfftfreq(size, d=1 / cfg["sample_rate"])
    for i, sensor in enumerate(cfg["sensors"]):
        block = x[:, :, 3 * i : 3 * i + 3]
        # Signal magnitude area per sample combines movement on all three axes.
        cols[sensor + "_sma"] = np.abs(block).sum(axis=2).mean(axis=1)
        centred = block - block.mean(axis=1, keepdims=True)
        for j, axis in enumerate("xyz"):
            z = block[:, :, j]
            key = sensor + "_" + axis + "_"
            cols[key + "mean"] = z.mean(axis=1)
            cols[key + "std"] = z.std(axis=1)
            cols[key + "min"] = z.min(axis=1)
            cols[key + "max"] = z.max(axis=1)
            # MAD is less sensitive to a single sudden spike than standard deviation.
            cols[key + "mad"] = np.median(abs(z - np.median(z, axis=1, keepdims=True)), axis=1)
            cols[key + "energy"] = (z**2).sum(axis=1)
            # Ignore zero Hz (constant offset) so the peak describes movement rhythm.
            power = abs(np.fft.rfft(centred[:, :, j], axis=1)[:, 1:]) ** 2
            total = power.sum(axis=1)
            cols[key + "hz"] = np.where(total > 0, freq[1:][power.argmax(axis=1)], 0)
            cols[key + "spectral_energy"] = total / size
            # A single strong frequency gives low entropy. Silence has zero entropy.
            p = power / np.where(total > 0, total, 1)[:, None]
            cols[key + "entropy"] = -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=1)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            u, v = centred[:, :, a], centred[:, :, b]
            denom = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            # A constant axis has undefined correlation. Represent it consistently as 0.
            cols[f"{sensor}_corr_{'xyz'[a]}{'xyz'[b]}"] = np.divide(
                (u * v).sum(axis=1), denom, out=np.zeros_like(denom), where=denom > 0
            )
    return pd.DataFrame(cols)
