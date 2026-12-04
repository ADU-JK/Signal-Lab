# Signal Lab

A small Digital Signal Processing (DSP) toolkit in Python. It generates a signal made of several tones, buries it in noise, finds the hidden frequencies with the **FFT**, then cleans it up with a **FIR filter designed from scratch**.

<!-- Add the plot after you run it: ![Signal Lab output](output/signal_lab.png) -->

## What it does
1. **Generates** a signal from several sine waves (default 50, 120 and 300 Hz) and adds noise at a chosen signal-to-noise ratio
2. **Analyzes** it with an FFT amplitude spectrum and detects the strongest frequencies, including ones that fall between FFT bins
3. **Filters** it with a low-pass, high-pass or band-pass FIR filter
4. **Plots** the time signal, the filter's frequency response, and the spectrum before and after filtering

## Concepts used
- **Nyquist limit:** the tone generator rejects any frequency above `fs/2`
- **Windowing (Hann):** reduces spectral leakage, with the amplitude rescaled so a sine of height 1 shows a peak of 1
- **Parabolic peak interpolation:** estimates a frequency more precisely than the FFT bin spacing
- **Windowed-sinc FIR design:** ideal sinc impulse response, cut to length and smoothed with a Hamming window
- **Spectral inversion:** turns a low-pass filter into a high-pass; subtracting two low-pass filters gives a band-pass
- **Linear phase:** filter taps are symmetric, so the waveform shape is not distorted

## Tech stack
Python, NumPy, Matplotlib, pytest. The filters and FFT analysis are written with NumPy only (no `scipy.signal`), so every step is visible.

## Project structure
```
signal-lab/
├── main.py              # command-line tool and plotting
├── signal_lab/
│   ├── signals.py       # tone generation and noise
│   ├── spectrum.py      # FFT spectrum and peak detection
│   └── filters.py       # FIR filter design and frequency response
└── tests/
    └── test_signal_lab.py
```

## How to run
```bash
git clone https://github.com/ADU-JK/signal-lab.git
cd signal-lab
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
The plot is saved to `output/signal_lab.png`. Add `--show` to open it in a window.

Try other settings:
```bash
python main.py --freqs 50 200 --snr 5 --filter highpass --cutoff 120
python main.py --filter bandpass --cutoff 80 160 --taps 201
```

## Run the tests
```bash
pytest
```

## Future improvements
- Load and analyze a real `.wav` audio file
- IIR filters (Butterworth) for comparison
- Spectrogram view (frequency over time)
