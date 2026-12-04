"""FIR filter design built from scratch (windowed-sinc method)."""
import numpy as np

KINDS = ("lowpass", "highpass", "bandpass")


def _check_cutoff(value, fs):
    if not 0 < value < fs / 2:
        raise ValueError(f"cutoff must be between 0 and fs/2 ({fs / 2} Hz), got {value}")


def _lowpass_taps(cutoff, fs, num_taps):
    """Ideal low-pass impulse response (a sinc), cut to length and smoothed."""
    fc = cutoff / fs                                  # cycles per sample
    n = np.arange(num_taps) - (num_taps - 1) / 2      # centered sample index
    taps = 2 * fc * np.sinc(2 * fc * n) * np.hamming(num_taps)
    return taps / np.sum(taps)                        # unity gain at 0 Hz


def design_fir(kind, cutoff, fs, num_taps=101):
    """Design FIR filter coefficients.

    kind    : 'lowpass', 'highpass' or 'bandpass'
    cutoff  : Hz (a single number, or (low, high) for bandpass)
    num_taps: filter length; more taps = sharper cutoff. Forced odd so the
              filter is symmetric, which gives linear phase (no waveform distortion).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if num_taps % 2 == 0:
        num_taps += 1

    if kind == "bandpass":
        try:
            low, high = cutoff
        except TypeError:
            raise ValueError("bandpass needs cutoff=(low, high)")
        _check_cutoff(low, fs)
        _check_cutoff(high, fs)
        if low >= high:
            raise ValueError("bandpass needs low < high")
        return _lowpass_taps(high, fs, num_taps) - _lowpass_taps(low, fs, num_taps)

    _check_cutoff(cutoff, fs)
    taps = _lowpass_taps(cutoff, fs, num_taps)
    if kind == "highpass":
        # Spectral inversion: (everything) minus (low frequencies) = high frequencies
        taps = -taps
        taps[(num_taps - 1) // 2] += 1.0
    return taps


def apply_fir(x, taps):
    """Filter a signal. 'same' keeps the output aligned with the input."""
    return np.convolve(x, taps, mode="same")


def frequency_response(taps, fs, n_fft=4096):
    """How much each frequency is scaled by the filter: (freqs_hz, gain)."""
    gain = np.abs(np.fft.rfft(taps, n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1 / fs)
    return freqs, gain
