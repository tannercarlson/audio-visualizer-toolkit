# %% [bash]
# pip install pydub soundfile scipy matplotlib tqdm

# %% Imports
from pydub import AudioSegment
import soundfile as sf
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from tqdm.auto import tqdm
import io, os

# %% CONFIG
AUDIO_PATH = "./input.mp3"  # ← your path
OUTPUT_MP4 = "./lissajous.mp4"
assert os.path.exists(AUDIO_PATH), "Audio file not found!"

TARGET_RATE = 48000   # Hz
DURATION    = 170     # s
WIN_SEC     = 0.05    # 50 ms window
HOP_SEC     = 0.01    # 10 ms hop
FPS         = int(1/HOP_SEC)
SIZE        = 640     # pixels (square)
DPI         = 80
BITRATE     = 2000    # kbps

# %% LOAD & PREP AUDIO
seg = AudioSegment.from_mp3(AUDIO_PATH)
buf = io.BytesIO(); seg.export(buf, format="wav"); buf.seek(0)
data, rate = sf.read(buf, dtype="float32")
if data.ndim == 1:
    data = np.stack([data, data], axis=1)
if rate != TARGET_RATE:
    data = sig.resample_poly(data, TARGET_RATE, rate, axis=0)
    rate = TARGET_RATE

# trim/pad
total_samps = int(DURATION * rate)
if len(data) < total_samps:
    reps = int(np.ceil(total_samps/len(data)))
    data = np.tile(data, (reps,1))[:total_samps]
else:
    data = data[:total_samps]

# %% SET UP FIGURE
fig, ax = plt.subplots(figsize=(SIZE/100, SIZE/100), dpi=DPI)
ax.set_xlim(-1,1); ax.set_ylim(-1,1)
ax.axis('off')
points, = ax.plot([], [], '.', ms=1, color='#a8d5e2')

# %% ANIMATE
writer = FFMpegWriter(fps=FPS, codec='h264', bitrate=BITRATE)
writer.setup(fig, OUTPUT_MP4, dpi=DPI)

win = int(WIN_SEC * rate)
hop = int(HOP_SEC * rate)
for i in tqdm(range(0, len(data)-win, hop), desc="Rendering Lissajous"):
    block = data[i:i+win]
    # normalize window to fit in [-1,1]
    L = block[:,0] / np.max(np.abs(block[:,0]) + 1e-6)
    R = block[:,1] / np.max(np.abs(block[:,1]) + 1e-6)
    points.set_data(L, R)
    writer.grab_frame()

writer.finish()
print("✅ Saved →", OUTPUT_MP4)
