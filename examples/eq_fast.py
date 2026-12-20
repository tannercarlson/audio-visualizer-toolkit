import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

# ── USER CONFIGURATION ────────────────────────────────────────────────────────
FILENAME      = "./input.mp3"
OUTPUT_GIF    = "./spectrum_fulltrack.gif"
TARGET_RATE   = 48000    # desired sample rate
WINDOW_SEC    = 0.05     # FFT window length (50 ms)
HOP_SEC       = 0.025    # hop size (50% overlap)
N_BINS        = 16       # bars to display
MAX_FRAMES    = 200      # cap total frames in GIF
FIGSIZE       = (4,2)    # smaller figure speeds up rendering
BRAND_BG      = "#a8d5e2"
BRAND_ACCENTS = ["#d0e4f4", "#b1c2cf"]
FPS           = int(1 / HOP_SEC)
# ──────────────────────────────────────────────────────────────────────────────

# ── LOAD & (OPTIONALLY) RESAMPLE ─────────────────────────────────────────────
data, rate = sf.read(FILENAME, dtype="float32")
if data.ndim > 1:
    data = data[:,0]
if rate != TARGET_RATE:
    import scipy.signal as sig
    data = sig.resample_poly(data, TARGET_RATE, rate)
    rate = TARGET_RATE

# ── WINDOW & FFT SETUP ────────────────────────────────────────────────────────
win_len  = int(WINDOW_SEC * rate)
hop_len  = int(HOP_SEC   * rate)
n_frames = max(1, (len(data) - win_len) // hop_len)
window   = np.hanning(win_len)
freqs    = np.fft.rfftfreq(win_len, d=1/rate)
bin_idxs = np.linspace(0, len(freqs)-1, N_BINS, dtype=int)

# ── BRAND COLORMAP ────────────────────────────────────────────────────────────
brand_cmap = LinearSegmentedColormap.from_list("brand", BRAND_ACCENTS)

# ── PLOT SETUP ────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=FIGSIZE)
bars = ax.bar(np.arange(N_BINS), np.zeros(N_BINS), align='center')
ax.set_ylim(0, 1)
ax.axis('off')
fig.patch.set_facecolor(BRAND_BG)
ax.set_facecolor(BRAND_BG)

# ── UPDATE ────────────────────────────────────────────────────────────────────
def update(frame):
    start = frame * hop_len
    chunk = data[start:start+win_len] * window
    mag   = np.abs(np.fft.rfft(chunk))
    vals  = mag[bin_idxs]
    vals  = vals / (np.max(vals) + 1e-6)
    for bar, h in zip(bars, vals):
        bar.set_height(h)
        bar.set_color(brand_cmap(h))
    return bars

# ── FRAME SAMPLING ────────────────────────────────────────────────────────────
# pick at most MAX_FRAMES evenly spaced over full n_frames
all_frames = np.arange(n_frames)
skip       = max(1, len(all_frames) // MAX_FRAMES)
frames     = all_frames[::skip]

# ── ANIMATE & SAVE ───────────────────────────────────────────────────────────
ani = FuncAnimation(fig, update, frames=frames, blit=True,
                    interval=HOP_SEC*1000)
writer = PillowWriter(fps=FPS)
ani.save(OUTPUT_GIF, writer=writer)
print(f"Saved {len(frames)}-frame GIF (≈{len(frames)*HOP_SEC:.1f}s) to {OUTPUT_GIF}")
