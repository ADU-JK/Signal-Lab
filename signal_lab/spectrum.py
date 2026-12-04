"""Frequency analysis with the FFT."""
import numpy as np


def compute_spectrum(x, fs):
    """Single-sided amplitude spectrum.

    A Hann window reduces "spectral leakage" (energy smearing into nearby
    frequencies). The result is scaled so a sine of amplitude A shows a peak
    of height A.
    """
    x = np.asarray(x, dtype=float)
    window = np.hanning(len(x))
    spectrum = np.fft.rfft(x * window)
    magnitude = 2 * np.abs(spectrum) / np.sum(window)
    magnitude[0] /= 2                      # DC and Nyquist have no mirror image
    if len(x) % 2 == 0:
        magnitude[-1] /= 2
    freqs = np.fft.rfftfreq(len(x), d=1 / fs)
    return freqs, magnitude


def find_peaks(freqs, magnitude, n=5, min_ratio=0.1):
    """Strongest spectral peaks as a list of (frequency_hz, amplitude).

    Only peaks at least `min_ratio` of the tallest one count. Parabolic
    interpolation estimates the frequency between FFT bins, which is more
    accurate than just reading the nearest bin.
    """
    df = freqs[1] - freqs[0]
    limit = min_ratio * magnitude.max()
    found = []
    for i in range(1, len(magnitude) - 1):
        left, mid, right = magnitude[i - 1], magnitude[i], magnitude[i + 1]
        if mid > left and mid >= right and mid >= limit:
            denom = left - 2 * mid + right
            shift = 0.5 * (left - right) / denom if denom != 0 else 0.0
            found.append(((i + shift) * df, mid))
    found.sort(key=lambda p: p[1], reverse=True)
    return found[:n]
