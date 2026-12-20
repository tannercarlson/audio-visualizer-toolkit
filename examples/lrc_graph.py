import os
path = "./input.mp3"
print(path, "→ exists?", os.path.exists(path))

# %% [bash]
# Ensure dependencies:
# pip install pydub soundfile scipy matplotlib tqdm

# %% Imports
from pydub import AudioSegment
import soundfile as sf
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from tqdm.auto import tqdm
import io
import os

# %% CONFIG
AUDIO_PATH = "./input.mp3"
OUTPUT_MP4 = "./LRC_graph.mp4"

# Verify path
assert os.path.exists(AUDIO_PATH), f"File not found: {AUDIO_PATH}"

TARGET_RATE   = 48000      # Hz
DURATION      = 170        # seconds
WINDOW_SEC    = 0.05       # 50 ms window
HOP_SEC       = 0.02       # 20 ms hop (~50 FPS)
FPS           = int(1/HOP_SEC)
WIDTH, HEIGHT = 640, 360   # px
DPI           = 60         # lower DPI for speed
BITRATE       = 2000       # kbps
LABELS        = ["L", "C", "R"]
COLORS        = ["#d0e4f4", "#a8d5e2", "#b1c2cf"]
EPS           = 1e-6

# %% LOAD & PREP AUDIO
seg = AudioSegment.from_mp3(AUDIO_PATH)
buf = io.BytesIO(); seg.export(buf, format="wav"); buf.seek(0)
data, rate = sf.read(buf, dtype="float32")
# Ensure stereo
if data.ndim == 1:
    data = np.stack([data, data], axis=1)
# Resample
if rate != TARGET_RATE:
    data = sig.resample_poly(data, TARGET_RATE, rate, axis=0)
    rate = TARGET_RATE
# Pad/trim to exact duration
total_samples = int(DURATION * rate)
if len(data) < total_samples:
    reps = int(np.ceil(total_samples / len(data)))
    data = np.tile(data, (reps, 1))[:total_samples]
else:
    data = data[:total_samples]

# %% CACHE L/R/C RMS
win  = int(WINDOW_SEC * rate)
hop  = int(HOP_SEC    * rate)
nfrm = (len(data) - win) // hop + 1
cache = np.zeros((nfrm, 3), dtype=float)

print("Caching L/C/R RMS values...")
for i in tqdm(range(nfrm), desc="Caching"):
    blk         = data[i*hop : i*hop+win]
    left        = blk[:,0]
    right       = blk[:,1]
    center      = 0.5 * (left + right)
    cache[i, 0] = np.sqrt(np.mean(left**2))
    cache[i, 1] = np.sqrt(np.mean(center**2))
    cache[i, 2] = np.sqrt(np.mean(right**2))
# Normalize each frame
cache /= (cache.max(axis=1, keepdims=True) + EPS)
print("Cache ready.")

# %% PLOT SETUP
fig, ax = plt.subplots(
    figsize=(WIDTH/100, HEIGHT/100),
    dpi=DPI,
    facecolor="white"
)
bars = ax.bar(LABELS, [0,0,0], color=COLORS)
ax.set_ylim(0,1)
ax.set_ylabel("Relative RMS")
ax.set_title("Left / Center / Right Levels Over Time")
plt.tight_layout()

# %% RENDER & SAVE
writer = FFMpegWriter(
    fps=FPS,
    codec='h264',
    bitrate=BITRATE,
    extra_args=['-preset','ultrafast']
)
writer.setup(fig, OUTPUT_MP4, dpi=DPI)

print("Rendering video...")
for vals in tqdm(cache, desc="Rendering LCR"):
    for bar, h in zip(bars, vals):
        bar.set_height(h)
    writer.grab_frame()
writer.finish()

print("✅ Saved L/C/R graph video →", OUTPUT_MP4)
