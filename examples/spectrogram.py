# ──────────────────────────────────────────────────────────────────────────────
# Run this cell once at the top of your notebook to install everything:


# If you plan to use ipywidgets (e.g. FileUpload), enable the extension:

# ──────────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────────
# 1) (Only once) Install prerequisites if you haven’t already:
#    !pip install soundfile matplotlib numpy scipy
# ──────────────────────────────────────────────────────────────────────────────



import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
import matplotlib.pyplot as plt
import matplotlib.mlab as mlab
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.animation import FuncAnimation, FFMpegWriter
import matplotlib as mpl

# ── Allow larger embed size (for Jupyter) ────────────────────────────────────
mpl.rcParams['animation.embed_limit'] = 100  # in MB

# ── USER CONFIGURATION ────────────────────────────────────────────────────────
FILENAME      = "./input.wav"  # your WAV path
OUTPUT_PATH   = "./spectrogram.mp4"        # where to save MP4
TARGET_RATE   = 48000                                               # downsample rate
BIT_DEPTH     = 24                                                  # simulate 24-bit depth
BRAND_BG      = "#a8d5e2"
BRAND_ACCENTS = ["#d0e4f4", "#b1c2cf"]
WINDOW_DUR    = 2.0      # seconds of spectrogram visible per frame
MAX_FRAMES    = 200      # cap total animation frames
# ──────────────────────────────────────────────────────────────────────────────

# ── LOAD & PREPROCESS AUDIO ───────────────────────────────────────────────────
data, rate = sf.read(FILENAME, dtype="float32")
if data.ndim > 1:
    data = data[:,0]
if rate != TARGET_RATE:
    data = resample_poly(data, TARGET_RATE, rate)
    rate = TARGET_RATE
max_val = 2**(BIT_DEPTH-1)-1
data = np.round(data*max_val)/max_val

# ── COMPUTE SPECTROGRAM ───────────────────────────────────────────────────────
NFFT, noverlap = 1024, 512
Pxx, freqs, times = mlab.specgram(data, NFFT=NFFT, Fs=rate, noverlap=noverlap)
Z = 10 * np.log10(Pxx + np.finfo(float).eps)

# ── SET UP ANIMATION ──────────────────────────────────────────────────────────
brand_cmap = LinearSegmentedColormap.from_list("brand", BRAND_ACCENTS)
total_cols = Z.shape[1]
stride     = max(1, total_cols // MAX_FRAMES)
frames     = list(range(0, total_cols, stride))
hop_time   = (NFFT - noverlap) / rate
win_cols   = int(WINDOW_DUR / hop_time)

fig, ax = plt.subplots(figsize=(8,4))
fig.patch.set_facecolor(BRAND_BG)
ax.set_facecolor(BRAND_BG)
ax.axis("off")

img = ax.imshow(
    Z[:, :win_cols],
    origin="lower",
    aspect="auto",
    extent=[times[0], times[win_cols], freqs[0], freqs[-1]],
    cmap=brand_cmap,
    vmin=Z.min(),
    vmax=Z.max()
)

def update(i):
    s, e = i, i + win_cols
    if e > total_cols:
        e = total_cols; s = e - win_cols
    img.set_data(Z[:, s:e])
    img.set_extent([times[s], times[e-1], freqs[0], freqs[-1]])
    return (img,)

ani = FuncAnimation(
    fig, update,
    frames=frames,
    interval=hop_time*1000,
    blit=True
)

# ── SAVE AS MP4 ──────────────────────────────────────────────────────────────
fps = min(30, int(1/hop_time))

# Option 1: Use a different writer that might be available
try:
    # Try using FFMpegWriter if available
    writer = FFMpegWriter(fps=fps, metadata={'artist':'You'}, bitrate=2000)
    ani.save(OUTPUT_PATH, writer=writer)
except (FileNotFoundError, RuntimeError):
    try:
        # Fall back to PillowWriter (doesn't require external dependencies)
        from matplotlib.animation import PillowWriter
        writer = PillowWriter(fps=fps)
        # Change output to gif since PillowWriter doesn't support mp4
        gif_output = OUTPUT_PATH.replace('.mp4', '.gif')
        ani.save(gif_output, writer=writer)
        print(f"Animation saved to {gif_output}")
    except Exception as e:
        # Last resort: just display the animation in the notebook
        print(f"Could not save animation: {e}")
        print("Displaying animation in notebook instead.")
        plt.close()  # Close the previous figure
        from IPython.display import display
        display(ani.to_jshtml())
else:
    print(f"Animation saved to {OUTPUT_PATH}")
