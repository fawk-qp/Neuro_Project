"""Tests for the deterministic synthetic EEG generator."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import analytics

CHANNELS = ["AF3", "F3", "FC5", "T7"]
STATE_LABELS = {"relax": 0, "concentration": 1, "fatigue": 2}


class SyntheticEEGTests(unittest.TestCase):
    """Contract tests for analytics.generate_synthetic_eeg."""

    def generate(self, **kwargs: object) -> pd.DataFrame:
        return analytics.generate_synthetic_eeg(**kwargs)

    def mean_band_power(self, df: pd.DataFrame, fs: int) -> dict[str, float]:
        powers: dict[str, float] = {}
        for name, (low, high) in analytics.EEGRhythmAnalyzer.RHYTHMS.items():
            per_channel = [
                analytics.EEGRhythmAnalyzer.bandpower(
                    df[channel].to_numpy(), fs, low, high
                )
                for channel in CHANNELS
            ]
            powers[name] = float(np.mean(per_channel))
        return powers

    def high_frequency_power(self, series: pd.Series, fs: int) -> float:
        """Power in 30-60 Hz, where the clean synthetic signal has no peaks."""
        return analytics.EEGRhythmAnalyzer.bandpower(
            series.to_numpy(), fs, 30.0, 60.0
        )

    def test_repeated_seed_is_deterministic(self) -> None:
        first = self.generate(seed=7)
        second = self.generate(seed=7)
        pd.testing.assert_frame_equal(first, second)

    def test_different_seeds_produce_different_signals(self) -> None:
        first = self.generate(seed=7)
        second = self.generate(seed=8)
        self.assertFalse(
            np.allclose(first[CHANNELS].to_numpy(), second[CHANNELS].to_numpy())
        )

    def test_default_shape_and_columns(self) -> None:
        df = self.generate()
        self.assertEqual(list(df.columns), CHANNELS + ["Label"])
        self.assertEqual(df.shape, (512, 5))

    def test_exact_shape_at_shortest_duration_and_lowest_rate(self) -> None:
        df = self.generate(duration_s=2.0, fs=64)
        self.assertEqual(list(df.columns), CHANNELS + ["Label"])
        self.assertEqual(df.shape, (128, 5))

    def test_channel_data_is_finite_float(self) -> None:
        df = self.generate(duration_s=3.0, fs=96)
        for channel in CHANNELS:
            self.assertTrue(
                np.issubdtype(df[channel].dtype, np.floating),
                msg=f"{channel} should hold float values",
            )
            values = df[channel].to_numpy()
            self.assertTrue(np.all(np.isfinite(values)), msg=f"{channel} is not finite")
            self.assertLess(float(np.max(np.abs(values))), 500.0)

    def test_labels_match_requested_states(self) -> None:
        for state, expected_label in STATE_LABELS.items():
            with self.subTest(state=state):
                df = self.generate(state=state, duration_s=2.0, fs=64)
                label = df["Label"]
                self.assertTrue(pd.api.types.is_numeric_dtype(label.dtype))
                self.assertTrue((label == expected_label).all())
                self.assertEqual(int(label.iloc[0]), expected_label)

    def test_relax_has_alpha_dominance(self) -> None:
        df = self.generate(state="relax", duration_s=4.0, fs=128)
        powers = self.mean_band_power(df, fs=128)
        alpha = powers["alpha"]
        self.assertGreater(alpha, powers["beta"], msg=str(powers))
        self.assertGreater(alpha, powers["theta"], msg=str(powers))
        self.assertGreater(alpha, powers["delta"], msg=str(powers))
        self.assertGreater(alpha, powers["theta"] + powers["delta"], msg=str(powers))

    def test_concentration_has_beta_dominance(self) -> None:
        df = self.generate(state="concentration", duration_s=4.0, fs=128)
        powers = self.mean_band_power(df, fs=128)
        beta = powers["beta"]
        self.assertGreater(beta, powers["alpha"], msg=str(powers))
        self.assertGreater(beta, powers["theta"], msg=str(powers))
        self.assertGreater(beta, powers["delta"], msg=str(powers))
        self.assertGreater(beta, powers["alpha"] + powers["theta"], msg=str(powers))

    def test_fatigue_has_theta_plus_delta_dominance(self) -> None:
        df = self.generate(state="fatigue", duration_s=4.0, fs=128)
        powers = self.mean_band_power(df, fs=128)
        slow = powers["theta"] + powers["delta"]
        self.assertGreater(slow, powers["alpha"], msg=str(powers))
        self.assertGreater(slow, powers["beta"], msg=str(powers))
        self.assertGreater(slow, powers["alpha"] + powers["beta"], msg=str(powers))

    def test_band_dominance_holds_at_shortest_duration_and_lowest_rate(self) -> None:
        cases = {
            "relax": "alpha",
            "concentration": "beta",
            "fatigue": "theta",
        }
        for state, dominant in cases.items():
            with self.subTest(state=state):
                df = self.generate(state=state, duration_s=2.0, fs=64)
                powers = self.mean_band_power(df, fs=64)
                if dominant == "theta":
                    slow = powers["theta"] + powers["delta"]
                    self.assertGreater(slow, powers["alpha"], msg=str(powers))
                    self.assertGreater(slow, powers["beta"], msg=str(powers))
                else:
                    self.assertEqual(
                        max(powers, key=powers.get),
                        dominant,
                        msg=str(powers),
                    )

    def test_unknown_state_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.generate(state="unknown")

    def test_duration_outside_bounds_raises_value_error(self) -> None:
        for duration in (1.99, 10.01, 0.0, -2.0, float("nan"), float("inf")):
            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):
                    self.generate(duration_s=duration)

    def test_sample_rate_outside_bounds_raises_value_error(self) -> None:
        for fs in (63, 257, 0, -128):
            with self.subTest(fs=fs):
                with self.assertRaises(ValueError):
                    self.generate(fs=fs)

    def test_invalid_noise_raises_value_error(self) -> None:
        for noise in (-0.01, -5.0, float("nan"), float("inf")):
            with self.subTest(noise=noise):
                with self.assertRaises(ValueError):
                    self.generate(noise=noise)

    def test_noise_above_maximum_raises_value_error(self) -> None:
        for noise in (analytics.MAX_NOISE + 0.01, 100.0, 1e308):
            with self.subTest(noise=noise):
                with self.assertRaises(ValueError):
                    self.generate(noise=noise)

    def test_maximum_noise_is_accepted_and_finite(self) -> None:
        df = self.generate(noise=analytics.MAX_NOISE, seed=13)
        self.assertEqual(df.shape, (512, 5))
        for channel in CHANNELS:
            values = df[channel].to_numpy()
            self.assertTrue(
                np.all(np.isfinite(values)),
                msg=f"{channel} is not finite at MAX_NOISE",
            )

    def test_noninteger_seed_raises_value_error(self) -> None:
        for seed in (1.5, "42", None):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    self.generate(seed=seed)

    def test_positive_noise_changes_every_channel(self) -> None:
        clean = self.generate(noise=0.0, seed=3)
        noisy = self.generate(noise=0.25, seed=3)
        for channel in CHANNELS:
            residual = noisy[channel].to_numpy() - clean[channel].to_numpy()
            residual_rms = float(np.sqrt(np.mean(np.square(residual))))
            self.assertGreater(
                residual_rms,
                0.5,
                msg=f"{channel} was unchanged by positive noise",
            )
            self.assertFalse(
                np.allclose(clean[channel].to_numpy(), noisy[channel].to_numpy()),
                msg=f"{channel} matches the clean signal",
            )

    def test_positive_noise_adds_high_frequency_power(self) -> None:
        clean = self.generate(noise=0.0, seed=3)
        noisy = self.generate(noise=0.25, seed=3)
        louder = self.generate(noise=0.5, seed=3)
        for channel in CHANNELS:
            clean_power = self.high_frequency_power(clean[channel], fs=128)
            noisy_power = self.high_frequency_power(noisy[channel], fs=128)
            louder_power = self.high_frequency_power(louder[channel], fs=128)
            self.assertLess(
                clean_power,
                1e-3,
                msg=f"{channel} already has high-frequency power without noise",
            )
            self.assertGreater(
                noisy_power,
                0.5,
                msg=f"{channel} gained no high-frequency power from noise",
            )
            self.assertGreater(
                noisy_power,
                clean_power * 100.0,
                msg=f"{channel} high-frequency power did not increase enough",
            )
            self.assertGreater(
                louder_power,
                noisy_power * 2.0,
                msg=f"{channel} high-frequency power did not scale with noise",
            )

    def test_state_dominance_survives_high_but_reasonable_noise(self) -> None:
        for state in STATE_LABELS:
            with self.subTest(state=state):
                df = self.generate(state=state, noise=0.75, seed=5)
                powers = self.mean_band_power(df, fs=128)
                slow = powers["theta"] + powers["delta"]
                if state == "relax":
                    self.assertGreater(powers["alpha"], powers["beta"], msg=str(powers))
                    self.assertGreater(powers["alpha"], slow, msg=str(powers))
                elif state == "concentration":
                    self.assertGreater(
                        powers["beta"],
                        powers["alpha"] + powers["theta"] + powers["delta"],
                        msg=str(powers),
                    )
                else:
                    self.assertGreater(
                        slow,
                        powers["alpha"] + powers["beta"],
                        msg=str(powers),
                    )

    def test_zero_noise_is_supported_and_deterministic(self) -> None:
        first = self.generate(noise=0.0, seed=11)
        second = self.generate(noise=0.0, seed=11)
        pd.testing.assert_frame_equal(first, second)


if __name__ == "__main__":
    unittest.main()
