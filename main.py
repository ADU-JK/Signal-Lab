"""Signal Lab - generate a noisy signal, find its frequencies, and filter it.

Examples:
  python main.py                                   # demo with defaults
  python main.py --freqs 50 200 --snr 5 --filter highpass --cutoff 120
  python main.py --filter bandpass --cutoff 80 160 --show
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from signal_lab import filters, signals, spectrum


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Generate, analyze and filter a signal.")
    p.add_argument("--freqs", type=float, nargs="+", default=[50, 120, 300], help="tone frequencies in Hz")
    p.add_argument("--fs", type=float, default=1000, help="sampling rate in Hz")
    p.add_argument("--duration", type=float, default=1.0, help="length in seconds")
    p.add_argument("--snr", type=float, default=15, help="signal-to-noise ratio in dB")
    p.add_argument("--filter", choices=filters.KINDS, default="lowpass")
    p.add_argument("--cutoff", type=float, nargs="+", default=[150],
                   help="cutoff in Hz (two numbers for bandpass)")
    p.add_argument("--taps", type=int, default=101, help="filter length")
    p.add_argument("--seed", type=int, default=0, help="random seed so results repeat")
    p.add_argument("--out", default="output/signal_lab.png", help="where to save the plot")
    p.add_argument("--show", action="store_true", help="open the plot in a window")
    return p.parse_args(argv)


def run(argv=None):
    args = parse_args(argv)
    if not args.show:
        matplotlib.use("Agg")  # draw to a file only, no window needed
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(args.seed)
    clean = signals.tone_mix(args.freqs, args.duration, args.fs)
    noisy = signals.add_noise(clean, args.snr, rng)

    cutoff = tuple(args.cutoff) if args.filter == "bandpass" else args.cutoff[0]
    taps = filters.design_fir(args.filter, cutoff, args.fs, args.taps)
    filtered = filters.apply_fir(noisy, taps)

    f_before, m_before = spectrum.compute_spectrum(noisy, args.fs)
    f_after, m_after = spectrum.compute_spectrum(filtered, args.fs)
    f_resp, gain = filters.frequency_response(taps, args.fs)
    t = signals.time_axis(args.duration, args.fs)

    def describe(f, m):
        return ", ".join(f"{hz:.1f} Hz (amp {amp:.2f})" for hz, amp in spectrum.find_peaks(f, m))

    print(f"Input tones     : {', '.join(f'{f:g} Hz' for f in args.freqs)}  (SNR {args.snr:g} dB)")
    print(f"Peaks found     : {describe(f_before, m_before)}")
    print(f"Filter          : {args.filter} {args.cutoff} Hz, {len(taps)} taps")
    print(f"Peaks after     : {describe(f_after, m_after)}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    view = slice(0, int(args.fs * 0.1))  # first 0.1 s so waves are readable
    axes[0, 0].plot(t[view], noisy[view], label="noisy", alpha=0.6)
    axes[0, 0].plot(t[view], filtered[view], label="filtered", linewidth=2)
    axes[0, 0].set(title="Time domain (first 0.1 s)", xlabel="Time (s)", ylabel="Amplitude")
    axes[0, 0].legend()
    axes[0, 1].plot(f_resp, gain, color="tab:green")
    axes[0, 1].set(title=f"{args.filter.capitalize()} filter response", xlabel="Frequency (Hz)", ylabel="Gain")
    axes[1, 0].plot(f_before, m_before, color="tab:red")
    axes[1, 0].set(title="Spectrum before filtering", xlabel="Frequency (Hz)", ylabel="Amplitude")
    axes[1, 1].plot(f_after, m_after, color="tab:blue")
    axes[1, 1].set(title="Spectrum after filtering", xlabel="Frequency (Hz)", ylabel="Amplitude")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"Plot saved to   : {out}")
    if args.show:
        plt.show()
    plt.close(fig)
    return out


if __name__ == "__main__":
    run()
