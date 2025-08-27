# fmcw_range_doppler_sim.py
# -------------------------
# Simple FMCW radar simulator: multi-target beat signal, range FFT,
# Doppler FFT (2D), and a basic peak picker.
#
# Usage:
#   pip install numpy matplotlib pandas
#   python fmcw_range_doppler_sim.py
#
# Figures are shown and also saved as PNGs in the current folder.

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from math import ceil, log2

# -----------------------------
# PARAMETERS (tweak me)
# -----------------------------
c = 299_792_458.0          # speed of light [m/s]
fc = 77e9                  # carrier frequency [Hz]
lam = c / fc               # wavelength [m]

BW = 200e6                 # FMCW bandwidth [Hz]  (e.g., 200 MHz ≈ 0.75 m resolution)
T_chirp = 100e-6           # chirp duration [s]   (e.g., 100 µs)
slope = BW / T_chirp       # chirp slope [Hz/s]

Fs = 5e6                   # ADC sampling rate [Hz]
Ns = int(T_chirp * Fs)     # samples per chirp
M = 256                    # number of chirps (slow-time)

noise_floor_dB = -35       # AWGN floor relative to max signal [dB]
window_fast = True         # Hann window on fast-time (range FFT)
window_slow = True         # Hann window on slow-time (Doppler FFT)

# Targets: range R [m], radial velocity v [m/s] (+ away, - toward), relative RCS/amplitude
targets = [
    {"R": 28.0,  "v": -12.0, "rcs": 1.0},   # approaching
    {"R": 52.0,  "v":  6.0,  "rcs": 0.8},   # receding
    {"R": 110.0, "v":  0.0,  "rcs": 0.5},   # stationary
]

# -----------------------------
# SIGNAL SYNTHESIS
# -----------------------------
S = np.zeros((M, Ns), dtype=np.complex128)

for m in range(M):
    t_m = m * T_chirp  # slow-time for Doppler progression
    for n in range(Ns):
        t = n / Fs
        s = 0.0 + 0.0j
        for tg in targets:
            R = tg["R"]; v = tg["v"]; a = tg["rcs"]
            tau = 2.0 * R / c
            fD  = 2.0 * v / lam
            fb  = slope * tau + fD  # beat frequency for up-chirp
            phase = 2.0 * np.pi * (fb * t + fD * t_m)
            s += a * np.exp(1j * phase)
        S[m, n] = s

# Add complex AWGN to reach approximate noise floor
max_sig = np.max(np.abs(S))
noise_sigma = max_sig * 10.0 ** (noise_floor_dB / 20.0) / np.sqrt(2.0)
noise = noise_sigma * (np.random.randn(M, Ns) + 1j * np.random.randn(M, Ns))
S_noisy = S + noise

# -----------------------------
# RANGE FFT (fast-time)
# -----------------------------
Nfft_range = 1 << ceil(log2(Ns))
win_fast = np.hanning(Ns) if window_fast else np.ones(Ns)
Sf = np.fft.fft(S_noisy * win_fast, n=Nfft_range, axis=1)

# Only positive beat frequencies map to positive ranges
R_bins = np.arange(Nfft_range // 2) * (Fs / Nfft_range)     # beat freq axis [Hz]
ranges_m = R_bins * c / (2.0 * slope)                        # range axis [m]

# Average magnitude across chirps → range profile
range_mag = np.mean(np.abs(Sf[:, :Nfft_range // 2]), axis=0)
range_mag_db = 20 * np.log10(range_mag / (np.max(range_mag) + 1e-12) + 1e-12)

# -----------------------------
# DOPPLER FFT (slow-time) → RANGE–DOPPLER MAP
# -----------------------------
Nfft_dopp = 1 << ceil(log2(M))
win_slow = np.hanning(M)[:, None] if window_slow else np.ones((M, 1))
Sd = np.fft.fftshift(np.fft.fft(Sf[:, :Nfft_range // 2] * win_slow, n=Nfft_dopp, axis=0), axes=0)

fd_axis = np.fft.fftshift(np.fft.fftfreq(Nfft_dopp, d=T_chirp))  # Doppler freq [Hz]
vel_axis = fd_axis * lam / 2.0                                   # velocity [m/s]

RD = np.abs(Sd)
RD_db = 20 * np.log10(RD / (RD.max() + 1e-12) + 1e-12)

# -----------------------------
# SIMPLE DETECTOR: top-K peaks
# -----------------------------
K = 8
flat_idx = np.argpartition(RD.ravel(), -K)[-K:]
rows, cols = np.unravel_index(flat_idx, RD.shape)
order = np.argsort(RD[rows, cols])[::-1]
rows, cols = rows[order], cols[order]

detections = []
for r, cidx in zip(rows, cols):
    detections.append({
        "Range [m]": float(ranges_m[cidx]),
        "Velocity [m/s]": float(vel_axis[r]),
        "Rel. Power [dB]": float(20*np.log10(RD[r, cidx] / (RD.max() + 1e-12) + 1e-12))
    })
det_df = pd.DataFrame(detections)
print("\nTop detections (unsupervised peak pick):")
print(det_df.to_string(index=False))

# -----------------------------
# PLOTS (shown & saved)
# -----------------------------
plt.figure(figsize=(8, 4.5))
plt.plot(ranges_m, range_mag_db)
plt.xlabel("Range [m]")
plt.ylabel("Magnitude [dB]")
plt.title("Average Range Profile")
plt.grid(True)
plt.tight_layout()
plt.savefig("range_profile.png", dpi=150)
plt.show()

plt.figure(figsize=(9, 6))
extent = [ranges_m[0], ranges_m[-1], vel_axis[0], vel_axis[-1]]
plt.imshow(RD_db, aspect='auto', origin='lower', extent=extent)
plt.xlabel("Range [m]")
plt.ylabel("Velocity [m/s]")
plt.title("Range–Doppler Map (dB, normalized)")
plt.colorbar(label="dB")
plt.tight_layout()
plt.savefig("range_doppler_map.png", dpi=150)
plt.show()

print("\nSaved:")
print(" - range_profile.png")
print(" - range_doppler_map.png")
