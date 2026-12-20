# %% [bash]


# %% Imports
from pydub import AudioSegment
import soundfile as sf
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap
from tqdm.auto import tqdm
import io

# %% CONFIG
AUDIO_PATH   = "./input.mp3"
OUTPUT_MP4   = "./spectrum_fulltrack.mp4"
TARGET_RATE  = 48000       # Hz
DURATION     = 170         # seconds
WINDOW_SEC   = 0.05        # 50 ms
HOP_SEC      = 0.01        # 10 ms
N_BINS       = 32
GAMMA        = 0.5
DECAY        = 0.95
WIDTH, HEIGHT= 1280, 720
FPS          = int(1/HOP_SEC)
BG_COLOR     = "white"
ACCENTS      = ["#d0e4f4", "#b1c2cf"]

# %% LOAD & PREP AUDIO
print("Loading and preparing audio...")
seg = AudioSegment.from_mp3(AUDIO_PATH)
buf = io.BytesIO(); seg.export(buf, format="wav"); buf.seek(0)
data, rate = sf.read(buf, dtype="float32")
if data.ndim > 1: data = data.mean(axis=1)
if rate != TARGET_RATE:
    data = sig.resample_poly(data, TARGET_RATE, rate)
    rate = TARGET_RATE

total_samples = int(DURATION * rate)
if len(data) < total_samples:
    reps = int(np.ceil(total_samples / len(data)))
    data = np.tile(data, reps)[:total_samples]
else:
    data = data[:total_samples]
print("Audio ready.")

# %% FFT & BINS SETUP
win    = int(WINDOW_SEC * rate)
hop    = int(HOP_SEC    * rate)
window = np.hanning(win)
freqs  = np.fft.rfftfreq(win, 1/rate)
log_f  = np.logspace(np.log10(20), np.log10(rate/2), N_BINS)
bins   = np.clip(np.searchsorted(freqs, log_f), 0, len(freqs)-1)

# %% PRECOMPUTE SPECTRA CACHE
total_frames = (len(data) - win) // hop + 1
cache = np.zeros((total_frames, N_BINS), dtype=float)
print("Precomputing FFT cache...")
for i in tqdm(range(total_frames), desc="FFT Cache"):
    chunk = data[i*hop : i*hop+win] * window
    mag   = np.abs(np.fft.rfft(chunk))[bins]
    vals  = mag / (mag.max() + 1e-6)
    cache[i] = vals ** GAMMA
print("FFT cache complete.")

# %% RENDER VIDEO
cmap   = LinearSegmentedColormap.from_list("brand", ACCENTS)
fig, ax = plt.subplots(figsize=(WIDTH/100, HEIGHT/100), dpi=50, facecolor=BG_COLOR)
bars = ax.bar(np.arange(N_BINS), 0, width=1.0, color=ACCENTS[0])
ax.set_facecolor(BG_COLOR)
ax.axis("off")
ax.set_xlim(-0.5, N_BINS - 0.5)
ax.set_ylim(0, 1)
plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)

writer = FFMpegWriter(fps=FPS, codec='h264', bitrate=4000)
print("Rendering frames to video...")
with writer.saving(fig, OUTPUT_MP4, dpi=50):
    prev_vals = np.zeros(N_BINS)
    for i in tqdm(range(total_frames), desc="Rendering"):
        vals = cache[i]
        prev_vals = np.maximum(vals, prev_vals * DECAY)
        for bar, h in zip(bars, prev_vals):
            bar.set_height(h)
            bar.set_color(cmap(h))
        writer.grab_frame()
print("✅ Saved video →", OUTPUT_MP4)
