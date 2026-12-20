from pydub import AudioSegment
import soundfile as sf
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from tqdm.auto import tqdm
import io

# ── CONFIG ────────────────────────────────────────────────────────────
AUDIO_PATH = "./input.mp3"  # your MP3 path
OUTPUT_MP4 = "./lie detector graph.mp4"                   # where to save
TARGET_RATE = 48000        # Hz
DURATION    = 170          # seconds
WIN_SEC     = 0.1          # 100 ms analysis window
HOP_SEC     = 0.05         # 50 ms hop
FPS         = int(1/HOP_SEC)
SIZE, DPI   = 640, 80      # px output and resolution
BITRATE     = 2000         # kbps video bitrate
LINE_WIDTH  = 3            # thickness of the line
# ────────────────────────────────────────────────────────────────────

# ── LOAD & PREP AUDIO ───────────────────────────────────────────────
seg = AudioSegment.from_mp3(AUDIO_PATH)
buf = io.BytesIO(); seg.export(buf, format="wav"); buf.seek(0)
data, rate = sf.read(buf, dtype="float32")

# Resample if needed
if rate != TARGET_RATE:
    data = sig.resample_poly(data, TARGET_RATE, rate, axis=0)
    rate = TARGET_RATE

# Mix to mono
mono = data.mean(axis=1) if data.ndim > 1 else data

# Trim or pad to exact duration
total_samples = int(DURATION * rate)
if len(mono) < total_samples:
    reps = int(np.ceil(total_samples / len(mono)))
    mono = np.tile(mono, reps)[:total_samples]
else:
    mono = mono[:total_samples]

# ── COMPUTE SPECTRAL CENTROID ────────────────────────────────────────
win    = int(WIN_SEC * rate)
hop    = int(HOP_SEC * rate)
frames = (len(mono) - win) // hop + 1
centroids = np.zeros(frames)
for i in tqdm(range(frames), desc="Computing centroid"):
    chunk = mono[i*hop : i*hop+win] * np.hanning(win)
    S     = np.abs(np.fft.rfft(chunk))
    freqs = np.fft.rfftfreq(win, 1/rate)
    centroids[i] = np.sum(freqs * S) / (np.sum(S) + 1e-6)

# Normalize to [0,1]
centroids /= (rate/2)
times = np.linspace(0, DURATION, frames)

# ── DRAW & EXPORT (CENTERED, DARKER THICKER LINE) ──────────────────────────
fig = plt.figure(figsize=(SIZE/100, SIZE/100), dpi=DPI, facecolor="white")

# center it vertically: 20% bottom, 60% height → 20% top
# new:  move up by giving more bottom margin and less height
ax = fig.add_axes([0.05, 0.35, 0.90, 0.40], facecolor="white")
ax.axis("off")
ax.set_xlim(0, DURATION)
ax.set_ylim(0, 1)

# darker, thicker line
LINE_COLOR = "#d0e4f4"
LINE_WIDTH = 3
line, = ax.plot([], [], lw=LINE_WIDTH, color=LINE_COLOR, zorder=2)

# preview one static frame so you can eyeball it
line.set_data(times, centroids)
plt.show()

# now encode
writer = FFMpegWriter(fps=FPS, codec="h264", bitrate=BITRATE)
writer.setup(fig, OUTPUT_MP4, dpi=DPI)
for idx in tqdm(range(frames), desc="Rendering centered centroid"):
    line.set_data(times[:idx+1], centroids[:idx+1])
    writer.grab_frame()
writer.finish()

print("✅ Saved centered centroid video →", OUTPUT_MP4)
