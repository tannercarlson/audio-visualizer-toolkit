# %% [bash]
# pip install pydub soundfile scipy matplotlib tqdm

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
AUDIO_PATH = "./input.mp3"  # your MP3 path
OUTPUT_MP4 = "./lie detector graph.mp4"
TARGET_RATE= 48000   # Hz
DURATION   = 170     # seconds
WIN_SEC    = 0.05    # 50 ms window
HOP_SEC    = 0.02    # 20 ms hop (~50 FPS)
FPS        = int(1/HOP_SEC)
WIDTH,HEIGHT = 640,360  # px
DPI         = 80
BITRATE     = 2000     # kbps
# ──────────────────────────────────────────────────────────────────────────────

# %% LOAD & PREP AUDIO
seg = AudioSegment.from_mp3(AUDIO_PATH)
buf = io.BytesIO(); seg.export(buf, format="wav"); buf.seek(0)
data, rate = sf.read(buf, dtype="float32")
if data.ndim==1:
    data = np.stack([data,data],axis=1)
if rate!=TARGET_RATE:
    data = sig.resample_poly(data, TARGET_RATE, rate, axis=0)
    rate = TARGET_RATE

total = int(DURATION*rate)
if len(data)<total:
    data = np.tile(data, (int(np.ceil(total/len(data))),1))[:total]
else:
    data = data[:total]

# %% CACHE L/R RMS
win = int(WIN_SEC*rate)
hop = int(HOP_SEC*rate)
nfr = (len(data)-win)//hop + 1
lr_cache = np.zeros((nfr,2),dtype=float)

for i in tqdm(range(nfr), desc="Caching L/R RMS"):
    blk = data[i*hop:i*hop+win]
    lr_cache[i,0] = np.sqrt((blk[:,0]**2).mean())
    lr_cache[i,1] = np.sqrt((blk[:,1]**2).mean())

# normalize each channel to [0,1]
lr_cache /= (lr_cache.max(axis=0,keepdims=True)+1e-6)

# %% FIGURE SETUP
cmap = LinearSegmentedColormap.from_list("blues", ["#d0e4f4","#3b82f6"])
fig, ax = plt.subplots(figsize=(WIDTH/100,HEIGHT/100),dpi=DPI,facecolor="white")
bars = ax.bar([0,1], [0,0], width=0.6, color=[cmap(0), cmap(0)], align="center")
ax.set_xlim(-0.5,1.5); ax.set_ylim(0,1)
ax.axis("off")

# %% ANIMATE & SAVE
writer = FFMpegWriter(fps=FPS, codec="h264", bitrate=BITRATE)
writer.setup(fig, OUTPUT_MP4, dpi=DPI)

for vals in tqdm(lr_cache, desc="Rendering L/R fader"):
    for bar, v in zip(bars, vals):
        bar.set_height(v)
        bar.set_color(cmap(v))
    writer.grab_frame()

writer.finish()
print("✅ Saved L/R fader →", OUTPUT_MP4)
