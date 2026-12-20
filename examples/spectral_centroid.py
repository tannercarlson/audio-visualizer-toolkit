from pydub import AudioSegment
import soundfile as sf
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from tqdm.auto import tqdm
import io

# ── CONFIG ───────────────────────────────────────────────────────────────────
AUDIO_PATH = "./input.mp3"  # ← your path
OUTPUT_MP4 = "./spetral_centroid.mp4"
TARGET_RATE = 48000     # Hz
DURATION    = 170       # seconds
WIN_SEC     = 0.05      # 50 ms window
HOP_SEC     = 0.01      # 10 ms hop
SKIP        = 4         # skip factor for slower motion
POINTS      = 300       # resolution around circle
BASE_R      = 0.3       # inner radius
AMP_R       = 0.4       # amplitude radius
SIZE, DPI   = 640, 80   # px square, DPI
BITRATE     = 2000      # kbps
LINE_WIDTH  = 3
# ──────────────────────────────────────────────────────────────────────────────

# Load & convert to mono WAV in memory
seg = AudioSegment.from_mp3(AUDIO_PATH)
buf = io.BytesIO(); seg.export(buf, format="wav"); buf.seek(0)
data, rate = sf.read(buf, dtype="float32")

# Resample if needed
if rate != TARGET_RATE:
    data = sig.resample_poly(data, TARGET_RATE, rate, axis=0)
    rate = TARGET_RATE

mono = data.mean(axis=1) if data.ndim>1 else data
total = int(DURATION * rate)
if len(mono) < total:
    mono = np.tile(mono, int(np.ceil(total/len(mono))))[:total]
else:
    mono = mono[:total]

# Prepare frame indices
win      = int(WIN_SEC * rate)
hop      = int(HOP_SEC * rate)
n_frames = (len(mono) - win) // hop
frames   = list(range(0, n_frames, SKIP))
interval = (DURATION * 1000) / len(frames)

# Precompute circle angles
angles = np.linspace(0, 2*np.pi, POINTS, endpoint=False)

# Set up Matplotlib figure & writer
fig, ax = plt.subplots(figsize=(SIZE/100, SIZE/100), dpi=DPI)
ax.axis('off')
line, = ax.plot([], [], lw=LINE_WIDTH, color='#a8d5e2')

writer = FFMpegWriter(fps=1000/interval, codec='h264', bitrate=BITRATE)
writer.setup(fig, OUTPUT_MP4, dpi=DPI)

# Animate: slide window, skip frames for slow motion
for i in tqdm(frames, desc="Rendering Slow Radial"):
    chunk = mono[i*hop : i*hop+win]
    idx   = np.linspace(0, len(chunk), POINTS, endpoint=False, dtype=int)
    wave  = chunk[idx] / (np.max(np.abs(chunk)) + 1e-6)
    radii = BASE_R + AMP_R * wave
    x = radii * np.cos(angles)
    y = radii * np.sin(angles)
    line.set_data(x, y)
    writer.grab_frame()

writer.finish()
print("✅ Saved slow radial waveform →", OUTPUT_MP4)
