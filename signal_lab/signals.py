"""Generating test signals."""
import numpy as np


def time_axis(duration, fs):
    """Sample times for `duration` seconds at `fs` samples per second."""
    return np.arange(int(round(duration * fs))) / fs


def tone_mix(freqs, duration, fs, amps=None):
    """Sum of sine waves, one per frequency (Hz). Default amplitude is 1 each."""
    freqs = list(freqs)
    amps = [1.0] * len(freqs) if amps is None else list(amps)
    if len(amps) != len(freqs):
        raise ValueError("amps and freqs must have the same length")
    if any(f <= 0 or f >= fs / 2 for f in freqs):
        raise ValueError("every frequency must be between 0 and fs/2 (the Nyquist limit)")
    t = time_axis(duration, fs)
    return sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(freqs, amps))


def add_noise(x, snr_db, rng=None):
    """Add white Gaussian noise so that signal power / noise power = snr_db."""
    rng = rng or np.random.default_rng()
    signal_power = np.mean(x ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    return x + rng.normal(0.0, np.sqrt(noise_power), size=len(x))
