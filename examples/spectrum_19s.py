# %% [bash]
# If you haven’t yet in this env:
# pip install pydub soundfile scipy matplotlib

# %% Imports
from pydub import AudioSegment
import soundfile as sf
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import io

# %% CONFIG
AUDIO_PATH   = "./input.mp3"
OUTPUT_MP4   = "./spectrum_fulltrack.mp4"
TARGET_RATE  = 48000       # Hz
DURATION     = 170         # seconds (2:50)
WINDOW_SEC   = 0.05        # 50 ms FFT window
HOP_SEC      = 0.02        # 20 ms hop
N_BINS       = 128         # number of bars
MAX_FRAMES   = 1000        # drawn frames cap
GAMMA        = 0.5         # 0.5 = sqrt compression
WIDTH, HEIGHT= 1280, 720   # px output
FPS          = int(1/HOP_SEC)
BG_COLOR     = "white"
ACCENTS      = ["#d0e4f4", "#b1c2cf"]  # bar colormap

# %% LOAD & PREP AUDIO
seg = AudioSegment.from_mp3(AUDIO_PATH)
buf = io.BytesIO()
seg.export(buf, format="wav")
buf.seek(0)
data, rate = sf.read(buf, dtype="float32")
if data.ndim>1: data = data.mean(axis=1)
if rate!=TARGET_RATE:
    data = sig.resample_poly(data, TARGET_RATE, rate)
    rate = TARGET_RATE

# pad/trim to exactly DURATION
total_samples = int(DURATION * rate)
if len(data) < total_samples:
    reps = int(np.ceil(total_samples/len(data)))
    data = np.tile(data, reps)[:total_samples]
else:
    data = data[:total_samples]

# %% FFT & BINS SETUP
win    = int(WINDOW_SEC * rate)
hop    = int(HOP_SEC    * rate)
window = np.hanning(win)
# log-spaced frequencies between 20 Hz and Nyquist
freqs    = np.fft.rfftfreq(win, 1/rate)
min_f    = 20
max_f    = rate/2
log_freq = np.logspace(np.log10(min_f), np.log10(max_f), N_BINS)
bins     = np.searchsorted(freqs, log_freq)

bins = np.clip(bins, 0, len(freqs)-1)

# %% FIGURE SETUP
cmap = LinearSegmentedColormap.from_list("brand", ACCENTS)
fig, ax = plt.subplots(
    figsize=(WIDTH/100, HEIGHT/100),
    dpi=100,
    facecolor=BG_COLOR
)
bars = ax.bar(
    np.arange(N_BINS),
    np.zeros(N_BINS),
    align='center',
    width=1.0,
    color=ACCENTS[0]
)
ax.set_facecolor(BG_COLOR)
ax.axis('off')
ax.set_xlim(-0.5, N_BINS-0.5)
ax.set_ylim(0, 1)
plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)

# %% UPDATE FUNCTION
def update(frame_idx):
    start = frame_idx * hop
    chunk = data[start:start+win] * window
    mag   = np.abs(np.fft.rfft(chunk))
    vals  = mag[bins]
    vals /= (vals.max() + 1e-6)
    # gamma compression
    vals = vals ** GAMMA

    for bar, v in zip(bars, vals):
        bar.set_height(v)
        bar.set_color(cmap(v))
    return bars

# %% FRAME SELECTION & TIMING
total_frames = (len(data) - win) // hop + 1
skip         = max(1, total_frames // MAX_FRAMES)
frames       = list(range(0, total_frames, skip))
n_drawn      = len(frames)
interval_ms  = (DURATION * 1000) / n_drawn
print(f"Drawing {n_drawn} frames at {interval_ms:.1f} ms → covers {DURATION}s")

# %% ANIMATE & SAVE
ani = FuncAnimation(
    fig, update,
    frames=frames,
    blit=True,
    interval=interval_ms
)
writer = FFMpegWriter(
    fps=1000/interval_ms,
    codec='h264',
    bitrate=8000
)
ani.save(OUTPUT_MP4, writer=writer)
print("✅ Saved full-length, high-def spectrum →", OUTPUT_MP4)
