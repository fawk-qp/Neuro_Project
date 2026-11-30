from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal
from typing import Any

class EEGInterpreter:
    """Generate clinical reports for classified mental states."""

    @staticmethod
    def get_clinical_report(state: str) -> dict[str, Any]:
        reports = {
            'Relax/Neutral': {
                "status_ru": "Stable wakefulness (Relaxation / Neutral state)",
                "color": "normal",
                "summary": "Alpha rhythm is normalized. There are no signs of psycho-emotional tension or fatigue.",
                "recommendations": [
                    "The current functional state is optimal for analytical work.",
                    "Maintaining the current pace of activity is recommended.",
                    "A scheduled break is acceptable in 60–90 minutes."
                ]
            },
            'Concentration': {
                "status_ru": "Active wakefulness (High concentration)",
                "color": "focus",
                "summary": "Marked alpha-rhythm depression with dominant beta activity.",
                "recommendations": [
                    "This state is characterized by maximum operator productivity.",
                    "To avoid premature depletion of attentional resources, limit external distractions.",
                    "Optimal working time: 40–50 minutes."
                ]
            },
            'Mental Fatigue': {
                "status_ru": "Pronounced mental fatigue (Asthenia)",
                "color": "fatigue",
                "summary": "Disorganization of the main cortical rhythms is recorded, with increased slow-wave activity.",
                "recommendations": [
                    "An immediate pause in demanding cognitive activity is recommended.",
                    "A 15-minute sensory-rest session is required.",
                    "Light physical exercise is recommended."
                ]
            }
        }
        return reports.get(state, {
            "status_ru": "Undetermined status",
            "color": "neutral",
            "summary": "Insufficient data.",
            "recommendations": ["Run another session."]
        })


class EEGRhythmAnalyzer:
    """Анализатор спектральной мощности ЭЭГ-ритмов."""

    RHYTHMS: dict[str, tuple[float, float]] = {
        'delta': (0.5, 4.0),    
        'theta': (4.0, 8.0),
        'alpha': (8.0, 13.0),
        'beta': (13.0, 30.0),
        'gamma': (30.0, 45.0)
    }

    @staticmethod
    def bandpower(data: np.ndarray, fs: int, low: float, high: float) -> float:
        """Расчет спектральной мощности в заданном диапазоне (Welch method)."""
        if len(data) < 8:
            return 0.0
        nperseg = min(256, len(data))
        freqs, psd = signal.welch(data, fs, nperseg=nperseg, window='hann')
        idx = np.logical_and(freqs >= low, freqs <= high)
        if not np.any(idx):
            return 0.0
        if hasattr(np, 'trapezoid'):
            return float(getattr(np, 'trapezoid')(psd[idx], freqs[idx]))
        return float(getattr(np, 'trapz')(psd[idx], freqs[idx]))

    @classmethod
    def analyze_channels(
        cls,
        df: pd.DataFrame,
        fs: int = 128,
        channels: list[str] | None = None
    ) -> pd.DataFrame:
        """Расчет мощности ритмов для каждого канала."""
        if channels is None:
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            channels = [c for c in numerical_cols if c.lower() not in ['label', 'id', 'unnamed: 0']]

        results: dict[str, dict[str, float]] = {}
        for ch in channels:
            # Явное приведение к np.ndarray для Pylance
            ch_data: np.ndarray = np.asarray(df[ch].dropna())
            if len(ch_data) == 0:
                continue
            results[ch] = {}
            for name, (low, high) in cls.RHYTHMS.items():
                results[ch][name] = cls.bandpower(ch_data, fs, low, high)

        return pd.DataFrame(results).T

    @classmethod
    def get_mean_rhythms(
        cls,
        df: pd.DataFrame,
        fs: int = 128,
        channels: list[str] | None = None
    ) -> dict[str, float]:
        """Средние значения мощности ритмов по всем каналам (мкВ2/Гц)."""
        channel_df = cls.analyze_channels(df, fs, channels)
        if channel_df.empty:
            return {name: 0.0 for name in cls.RHYTHMS}
        # Явное приведение типа для Pylance
        mean_values: dict[str, float] = {}
        for col in channel_df.columns:
            mean_values[str(col)] = float(channel_df[col].mean())
        return mean_values

    @classmethod
    def get_rhythm_summary(
        cls,
        df: pd.DataFrame,
        fs: int = 128,
        channels: list[str] | None = None
    ) -> dict[str, Any]:
        """Расширенное резюме с максимальным ритмом и доминантой."""
        means = cls.get_mean_rhythms(df, fs, channels)
        if not means:
            return {"dominant_rhythm": "unknown", "dominant_value": 0.0, "mean_powers": means, "total_power": 0.0}

        dominant = max(means.keys(), key=lambda k: means[k])
        return {
            "dominant_rhythm": dominant,
            "dominant_value": round(means[dominant], 6),
            "mean_powers": {k: round(v, 6) for k, v in means.items()},
            "total_power": round(sum(means.values()), 6)
        }


SYNTHETIC_CHANNELS: tuple[str, ...] = ("AF3", "F3", "FC5", "T7")
SYNTHETIC_STATE_LABELS: dict[str, int] = {
    "relax": 0,
    "concentration": 1,
    "fatigue": 2,
}
# Upper bound for the additive-noise fraction. Beyond this value the scaled
# white noise dominates the microvolt-scale signal and can overflow float64,
# breaking the documented finite-output contract.
MAX_NOISE: float = 10.0

# Band centre frequencies and per-state peak amplitudes in microvolts.
SYNTHETIC_BAND_FREQUENCIES: dict[str, float] = {
    "delta": 2.0,
    "theta": 6.0,
    "alpha": 10.0,
    "beta": 20.0,
}
SYNTHETIC_STATE_AMPLITUDES: dict[str, dict[str, float]] = {
    "relax": {"delta": 3.0, "theta": 5.0, "alpha": 18.0, "beta": 4.0},
    "concentration": {"delta": 2.0, "theta": 3.0, "alpha": 4.0, "beta": 18.0},
    "fatigue": {"delta": 11.0, "theta": 16.0, "alpha": 5.0, "beta": 4.0},
}


def _is_real_number(value: Any) -> bool:
    """Return True for real numeric scalars, excluding booleans."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def generate_synthetic_eeg(
    duration_s: float = 4.0,
    fs: int = 128,
    state: str = "relax",
    noise: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic multi-channel synthetic EEG segment.

    Parameters
    ----------
    duration_s:
        Segment length in seconds. Must be between 2 and 10 inclusive.
    fs:
        Sampling rate in Hz. Must be an integer between 64 and 256 inclusive.
    state:
        One of ``"relax"`` (label 0), ``"concentration"`` (label 1) or
        ``"fatigue"`` (label 2).
    noise:
        Standard deviation of additive white Gaussian noise, expressed as a
        fraction of the clean per-channel signal RMS. Must be finite and
        between 0 and ``MAX_NOISE`` (10.0) inclusive. The upper bound keeps
        the output finite in float64 arithmetic.
    seed:
        Integer seed for ``numpy.random.default_rng``.

    Returns
    -------
    pandas.DataFrame
        Columns ``AF3``, ``F3``, ``FC5``, ``T7`` and ``Label`` with one row
        per sample. Channel values are finite floats in microvolts.
    """
    if not _is_real_number(duration_s) or not np.isfinite(float(duration_s)):
        raise ValueError("duration_s must be a finite real number")
    duration_value = float(duration_s)
    if not 2.0 <= duration_value <= 10.0:
        raise ValueError("duration_s must be between 2 and 10 seconds")

    if not isinstance(fs, (int, np.integer)) or isinstance(fs, bool):
        raise ValueError("fs must be an integer sample rate")
    fs_value = int(fs)
    if not 64 <= fs_value <= 256:
        raise ValueError("fs must be between 64 and 256 Hz")

    if not isinstance(state, str):
        raise ValueError("state must be a string")
    state_key = state.strip().lower()
    if state_key not in SYNTHETIC_STATE_LABELS:
        valid = ", ".join(sorted(SYNTHETIC_STATE_LABELS))
        raise ValueError(f"unknown state {state!r}; expected one of: {valid}")

    if not _is_real_number(noise) or not np.isfinite(float(noise)):
        raise ValueError("noise must be a finite real number")
    noise_value = float(noise)
    if noise_value < 0.0:
        raise ValueError("noise must be non-negative")
    if noise_value > MAX_NOISE:
        raise ValueError(f"noise must be at most {MAX_NOISE:g}")

    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    seed_value = int(seed)

    n_samples = int(round(duration_value * fs_value))
    time = np.arange(n_samples, dtype=np.float64) / fs_value
    rng = np.random.default_rng(seed_value)
    amplitudes = SYNTHETIC_STATE_AMPLITUDES[state_key]

    channel_data: dict[str, np.ndarray] = {}
    for channel in SYNTHETIC_CHANNELS:
        channel_gain = float(rng.uniform(0.8, 1.2))
        signal = np.zeros(n_samples, dtype=np.float64)
        for band, frequency in SYNTHETIC_BAND_FREQUENCIES.items():
            amplitude = amplitudes[band] * channel_gain * float(rng.uniform(0.9, 1.1))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            jittered_frequency = frequency * float(rng.uniform(0.97, 1.03))
            signal += amplitude * np.sin(
                2.0 * np.pi * jittered_frequency * time + phase
            )
        if noise_value > 0.0:
            signal_rms = float(np.sqrt(np.mean(np.square(signal))))
            signal += rng.standard_normal(n_samples) * noise_value * signal_rms
        channel_data[channel] = signal

    df = pd.DataFrame(channel_data, columns=list(SYNTHETIC_CHANNELS))
    df["Label"] = np.full(n_samples, SYNTHETIC_STATE_LABELS[state_key], dtype=np.int64)
    return df
