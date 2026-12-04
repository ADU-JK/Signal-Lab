import numpy as np
import pytest

import main
from signal_lab import filters, signals, spectrum

FS = 1000


def amplitude_at(x, freq):
    freqs, mag = spectrum.compute_spectrum(x, FS)
    return mag[np.argmin(np.abs(freqs - freq))]


# ---------- signals ----------
def test_tone_mix_length_and_amplitude():
    x = signals.tone_mix([50], 1.0, FS, amps=[2.0])
    assert len(x) == FS
    assert np.max(np.abs(x)) == pytest.approx(2.0, abs=0.01)


def test_tone_above_nyquist_is_rejected():
    with pytest.raises(ValueError):
        signals.tone_mix([600], 1.0, FS)  # Nyquist limit is 500 Hz


def test_amps_and_freqs_must_match():
    with pytest.raises(ValueError):
        signals.tone_mix([50, 100], 1.0, FS, amps=[1.0])


def test_noise_matches_requested_snr():
    clean = signals.tone_mix([50], 10.0, FS)
    noisy = signals.add_noise(clean, 10, np.random.default_rng(1))
    noise = noisy - clean
    measured = 10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2))
    assert measured == pytest.approx(10, abs=0.3)


# ---------- spectrum ----------
def test_single_tone_peak_has_right_frequency_and_height():
    x = signals.tone_mix([50], 1.0, FS)
    freqs, mag = spectrum.compute_spectrum(x, FS)
    peak_freq, peak_amp = spectrum.find_peaks(freqs, mag)[0]
    assert peak_freq == pytest.approx(50, abs=0.5)
    assert peak_amp == pytest.approx(1.0, abs=0.05)


def test_three_tones_are_all_found():
    x = signals.tone_mix([50, 120, 300], 1.0, FS)
    freqs, mag = spectrum.compute_spectrum(x, FS)
    found = sorted(round(f) for f, _ in spectrum.find_peaks(freqs, mag, n=3))
    assert found == [50, 120, 300]


def test_frequency_between_bins_is_estimated_accurately():
    x = signals.tone_mix([123.4], 1.0, FS)  # not an exact FFT bin
    freqs, mag = spectrum.compute_spectrum(x, FS)
    assert spectrum.find_peaks(freqs, mag)[0][0] == pytest.approx(123.4, abs=0.3)


def test_tones_still_found_in_noise():
    x = signals.add_noise(signals.tone_mix([80, 220], 2.0, FS), 5, np.random.default_rng(3))
    freqs, mag = spectrum.compute_spectrum(x, FS)
    found = sorted(round(f) for f, _ in spectrum.find_peaks(freqs, mag, n=2))
    assert found == [80, 220]


# ---------- filters ----------
def test_lowpass_keeps_low_tone_and_removes_high_tone():
    x = signals.tone_mix([50, 300], 1.0, FS)
    y = filters.apply_fir(x, filters.design_fir("lowpass", 150, FS))
    assert amplitude_at(y, 50) == pytest.approx(1.0, abs=0.05)
    assert amplitude_at(y, 300) < 0.02


def test_highpass_keeps_high_tone_and_removes_low_tone():
    x = signals.tone_mix([50, 300], 1.0, FS)
    y = filters.apply_fir(x, filters.design_fir("highpass", 150, FS))
    assert amplitude_at(y, 300) == pytest.approx(1.0, abs=0.05)
    assert amplitude_at(y, 50) < 0.02


def test_bandpass_keeps_only_the_middle_tone():
    x = signals.tone_mix([50, 150, 350], 1.0, FS)
    y = filters.apply_fir(x, filters.design_fir("bandpass", (100, 200), FS, num_taps=201))
    assert amplitude_at(y, 150) == pytest.approx(1.0, abs=0.08)
    assert amplitude_at(y, 50) < 0.03
    assert amplitude_at(y, 350) < 0.03


def test_lowpass_has_unity_gain_at_zero_hz():
    assert np.sum(filters.design_fir("lowpass", 100, FS)) == pytest.approx(1.0)


def test_filter_is_symmetric_for_linear_phase():
    taps = filters.design_fir("lowpass", 100, FS)
    assert np.allclose(taps, taps[::-1])


def test_even_tap_count_is_made_odd():
    assert len(filters.design_fir("lowpass", 100, FS, num_taps=100)) == 101


def test_gain_is_half_at_the_cutoff_frequency():
    freqs, gain = filters.frequency_response(filters.design_fir("lowpass", 150, FS, 201), FS)
    assert gain[np.argmin(np.abs(freqs - 150))] == pytest.approx(0.5, abs=0.05)


def test_more_taps_gives_a_sharper_cutoff():
    def gain_at_200(taps):
        freqs, gain = filters.frequency_response(filters.design_fir("lowpass", 150, FS, taps), FS)
        return gain[np.argmin(np.abs(freqs - 200))]
    assert gain_at_200(201) < gain_at_200(31)


@pytest.mark.parametrize("kind, cutoff", [("lowpass", 0), ("lowpass", 600), ("bandpass", (200, 100)), ("bandpass", 150)])
def test_bad_cutoffs_are_rejected(kind, cutoff):
    with pytest.raises(ValueError):
        filters.design_fir(kind, cutoff, FS)


def test_unknown_filter_kind_is_rejected():
    with pytest.raises(ValueError):
        filters.design_fir("notch", 100, FS)


# ---------- command line ----------
def test_cli_creates_a_plot(tmp_path, capsys):
    out = tmp_path / "plot.png"
    main.run(["--out", str(out)])
    assert out.exists() and out.stat().st_size > 1000
    assert "Peaks found" in capsys.readouterr().out
