import soundfile as sf
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from PIL import Image
from tqdm.auto import tqdm

# ── CONFIG ────────────────────────────────────────────────────────────────
AUDIO_PATH  = "./input.wav"
IMG_PATH    = "./image.png"
OUTPUT_GIF  = "./grid_animation_highres.gif"

TARGET_RATE = 48000    # Hz
DURATION    = 15        # seconds to render
FPS         = 24       # GIF frames per second
SKIP        = 2        # draw every 2nd frame
WINDOW_SEC  = 2.0      # seconds shown in each waveform window

BRAND_MAIN    = "#a8d5e2"
BRAND_ACCENTS = ["#d0e4f4", "#b1c2cf"]
FIG_W, FIG_H  = 12, 8   # inches
MAX_SCALE     = 1.2     # maximum cloud scale for padding
# ──────────────────────────────────────────────────────────────────────────────

# ── LOAD & TRIM AUDIO ────────────────────────────────────────────────────────
print("Loading audio…")
data, rate = sf.read(AUDIO_PATH, dtype="float32")
mono = data.mean(axis=1) if data.ndim>1 else data
if rate != TARGET_RATE:
    mono = sig.resample_poly(mono, TARGET_RATE, rate)
    rate = TARGET_RATE

n_samps = int(DURATION * rate)
mono    = np.tile(mono, int(np.ceil(n_samps/len(mono))))[:n_samps]
t       = np.arange(n_samps) / rate

# ── RMS ENVELOPE ────────────────────────────────────────────────────────────
print("Computing RMS envelope…")
win_env  = int(0.05 * rate)
env_full = np.sqrt(np.convolve(mono**2,
                               np.ones(win_env)/win_env,
                               mode="same"))
env_full /= env_full.max()

# ── FRAME TIMES & ENV SAMPLES ───────────────────────────────────────────────
n_frames    = int(DURATION * FPS * SKIP)
frame_times = np.linspace(0, DURATION, n_frames)
idxs_env    = np.clip((frame_times * rate).astype(int),
                     0, len(env_full)-1)
env_frames  = env_full[idxs_env]

# ── FFT SPECTRA & CENTROIDS ─────────────────────────────────────────────────
print("Precomputing spectra & centroids…")
win_fft   = 1024
hop_fft   = int(rate / (FPS*SKIP))
freqs     = np.fft.rfftfreq(win_fft, 1/rate)
spectra   = np.zeros((n_frames, len(freqs)))
centroids = np.zeros(n_frames)
pad_fft   = np.pad(mono, (0, win_fft), mode='wrap')

for i in tqdm(range(n_frames), desc="FFT / centroids"):
    idx   = i * hop_fft
    chunk = pad_fft[idx:idx+win_fft] * np.hanning(win_fft)
    S     = np.abs(np.fft.rfft(chunk))
    spectra[i]   = S / (S.max() + 1e-6)
    centroids[i] = (freqs*S).sum() / (S.sum()+1e-6) / (rate/2)

# ── L/R RMS ─────────────────────────────────────────────────────────────────
print("Precomputing L/R RMS…")
lr_rms = np.zeros((n_frames,2))
pad_env = np.pad(mono, (0, win_env), mode='wrap')
for i in tqdm(range(n_frames), desc="L/R RMS"):
    idx = i * hop_fft
    r   = np.sqrt((pad_env[idx:idx+win_env]**2).mean())
    lr_rms[i] = [r, r]
lr_rms /= lr_rms.max(axis=0)

# ── SETUP FIGURE & AXES ──────────────────────────────────────────────────────
print("Setting up figure…")
img        = Image.open(IMG_PATH)
im_w, im_h = img.width, img.height

fig, axs = plt.subplots(3,3, figsize=(FIG_W, FIG_H))
for ax in axs.flatten():
    ax.axis('off')

# Top row: waveforms + envelope
ax_w1, ax_env, ax_w2 = axs[0]
line_w1, = ax_w1.plot([], [], color=BRAND_MAIN)
line_w2, = ax_w2.plot([], [], color=BRAND_MAIN)
ax_w1.set_xlim(0, WINDOW_SEC); ax_w1.set_ylim(mono.min(), mono.max())
ax_w2.set_xlim(0, WINDOW_SEC); ax_w2.set_ylim(mono.min(), mono.max())
line_env, = ax_env.plot([], [], color=BRAND_ACCENTS[0])
ax_env.set_xlim(0, DURATION); ax_env.set_ylim(0,1)

# Middle row: LR bars + image
ax_lr1, ax_img, ax_lr2 = axs[1]
bars_lr1 = ax_lr1.bar([0,1],[0,0], color=BRAND_ACCENTS, width=0.6)
bars_lr2 = ax_lr2.bar([0,1],[0,0], color=BRAND_ACCENTS, width=0.6)
ax_lr1.set_ylim(0,1); ax_lr2.set_ylim(0,1)
im_artist = ax_img.imshow(img)
# pad axes so scaled cloud never clips
pad_x = im_w * (MAX_SCALE - 1)/2
pad_y = im_h * (MAX_SCALE - 1)/2
ax_img.set_xlim(-pad_x, im_w + pad_x)
ax_img.set_ylim(im_h + pad_y, -pad_y)

# Bottom row: centroids + spectrum
ax_c1, ax_spec, ax_c2 = axs[2]
bar_c1    = ax_c1.bar([0],[0], color=BRAND_MAIN, width=0.6)
bar_c2    = ax_c2.bar([0],[0], color=BRAND_MAIN, width=0.6)
ax_c1.set_ylim(0,1); ax_c2.set_ylim(0,1)
line_spec, = ax_spec.plot([], [], color=BRAND_ACCENTS[1])
ax_spec.set_xlim(freqs.min(), freqs.max()); ax_spec.set_ylim(0,1)

# ── RENDER & SAVE GIF ────────────────────────────────────────────────────────
print("Rendering frames…")
writer = PillowWriter(fps=FPS)
writer.setup(fig, OUTPUT_GIF, dpi=200)   # high-res output

for i in tqdm(range(0, n_frames, SKIP), desc="Rendering frames"):
    t0 = frame_times[i]
    m  = (t>=t0) & (t<t0+WINDOW_SEC)

    # waveforms
    line_w1.set_data(t[m]-t0, mono[m])
    line_w2.set_data(t[m]-t0, mono[m])
    # envelope
    line_env.set_data(frame_times[:i], env_frames[:i])
    # LR bars
    for bar, val in zip(bars_lr1, lr_rms[i]): bar.set_height(val)
    for bar, val in zip(bars_lr2, lr_rms[i]): bar.set_height(val)
    # cloud scaling
    e     = env_frames[i]
    scale = 0.8 + 0.4*e
    w, h  = im_w*scale, im_h*scale
    x0, y0 = (im_w-w)/2, (im_h-h)/2
    im_artist.set_extent([x0, x0+w, y0+h, y0])
    # centroids
    bar_c1[0].set_height(centroids[i])
    bar_c2[0].set_height(centroids[i])
    # spectrum
    line_spec.set_data(freqs, spectra[i])

    writer.grab_frame()

writer.finish()
print(f"✅ Saved high-res GIF → {OUTPUT_GIF}")

import soundfile as sf
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm

# ── CONFIG ───────────────────────────────────────────────────────
AUDIO_PATH  = "./input.wav"
FRAME_DIR   = "./frames"
DURATION    = 15         # seconds of audio/frames
FPS         = 24         # frames per second
W, H        = 512, 512   # frame size
COLOR       = "#d0e4f4"
BG_COLOR    = (0, 0, 0, 255)

# ── SETUP ─────────────────────────────────────────────────────────
os.makedirs(FRAME_DIR, exist_ok=True)
NUM_FRAMES = DURATION * FPS

# ── LOAD AUDIO ────────────────────────────────────────────────────
print("Loading audio...")
data, rate = sf.read(AUDIO_PATH, dtype="float32")
mono = data.mean(axis=1) if data.ndim > 1 else data

n_samps = int(DURATION * rate)
if len(mono) < n_samps:
    mono = np.tile(mono, int(np.ceil(n_samps / len(mono))))[:n_samps]
else:
    mono = mono[:n_samps]

# ── COMPUTE ENVELOPE ──────────────────────────────────────────────
print("Computing envelope...")
win_env  = int(0.05 * rate)
env_full = np.sqrt(np.convolve(mono**2, np.ones(win_env)/win_env, mode="same"))
env_full /= env_full.max()

# Sample envelope at each frame time
frame_times = np.linspace(0, DURATION, NUM_FRAMES)
env_idx     = np.clip((frame_times * rate).astype(int), 0, len(env_full)-1)
env_vals    = env_full[env_idx]

# Load cloud image once
CLOUD_PATH = "./image.png"
cloud_img = Image.open(CLOUD_PATH).convert("RGBA")
cloud_w, cloud_h = cloud_img.size

# Generate frames
for i in tqdm(range(NUM_FRAMES)):
    img = Image.new("RGBA", (W, H), BG_COLOR)

    bounce = np.sin(2 * np.pi * i / NUM_FRAMES)
    y = int(H//2 + bounce * 100 * env_vals[i])

    img.paste(cloud_img, (W//2 - cloud_w//2, y - cloud_h//2), mask=cloud_img)

    img.save(f"{FRAME_DIR}/frame_{i:04d}.png")

import soundfile as sf
import numpy as np
import os
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

# ── CONFIG ───────────────────────────────────────────────────────
AUDIO_PATH  = "./input.wav"
CLOUD_PATH  = "./image.png"
FRAME_DIR   = "./frames"
DURATION    = 15         # seconds of audio/frames
FPS         = 24         # frames per second
W, H        = 512, 512   # final frame size
GRID_ROWS, GRID_COLS = 3, 3
BOUNCE_AMPLITUDE = 25
BG_COLOR = (0, 0, 0, 0)  # transparent background!

# ── SETUP ─────────────────────────────────────────────────────────
os.makedirs(FRAME_DIR, exist_ok=True)
NUM_FRAMES = DURATION * FPS

# ── LOAD AUDIO ────────────────────────────────────────────────────
print("Loading audio...")
data, rate = sf.read(AUDIO_PATH, dtype="float32")
mono = data.mean(axis=1) if data.ndim > 1 else data

n_samps = int(DURATION * rate)
if len(mono) < n_samps:
    mono = np.tile(mono, int(np.ceil(n_samps / len(mono))))[:n_samps]
else:
    mono = mono[:n_samps]

# ── COMPUTE ENVELOPE ──────────────────────────────────────────────
print("Computing envelope...")
win_env  = int(0.05 * rate)
env_full = np.sqrt(np.convolve(mono**2, np.ones(win_env)/win_env, mode="same"))
env_full /= env_full.max()

# Sample envelope at each frame time
frame_times = np.linspace(0, DURATION, NUM_FRAMES)
env_idx     = np.clip((frame_times * rate).astype(int), 0, len(env_full)-1)
env_vals    = env_full[env_idx]

# ── LOAD AND RESIZE CLOUD IMAGE ───────────────────────────────────
cloud_img = Image.open(CLOUD_PATH).convert("RGBA")
target_w = W // (GRID_COLS + 1)
target_h = H // (GRID_ROWS + 1)
cloud_img = cloud_img.resize((target_w, target_h), Image.LANCZOS)
cloud_w, cloud_h = cloud_img.size

# ── PRECOMPUTE GRID POSITIONS ─────────────────────────────────────
x_positions = np.linspace(W // (2*GRID_COLS), W - W // (2*GRID_COLS), GRID_COLS)
y_positions = np.linspace(H // (2*GRID_ROWS), H - H // (2*GRID_ROWS), GRID_ROWS)
grid_positions = [(int(x), int(y)) for y in y_positions for x in x_positions]

# ── GENERATE FRAMES ───────────────────────────────────────────────
print("Generating frames...")
for i in tqdm(range(NUM_FRAMES)):
    img = Image.new("RGBA", (W, H), BG_COLOR)

    # One bounce value for all clouds
    bounce = np.sin(2 * np.pi * i / NUM_FRAMES)
    offset_y = int(bounce * BOUNCE_AMPLITUDE * env_vals[i])

    for x, y in grid_positions:
        img.paste(cloud_img, (x - cloud_w//2, y - cloud_h//2 + offset_y), mask=cloud_img)

    img.save(f"{FRAME_DIR}/frame_{i:04d}.png")

# ───────────────────────────────────────────────────────────────
# STEP 1: GENERATE FRAMES (3x3 bouncing clouds, transparent BG)
# ───────────────────────────────────────────────────────────────
import soundfile as sf
import numpy as np
import os
from PIL import Image
from tqdm.auto import tqdm
from math import ceil

# ── CONFIG ───────────────────────────────────────────────────────
AUDIO_PATH  = "./input.wav"
CLOUD_PATH  = "./image.png"
FRAME_DIR   = "./frames"
FPS         = 24         # frames per second
W, H        = 512, 512   # frame size
GRID_ROWS, GRID_COLS = 3, 3
BOUNCE_AMPLITUDE = 25
BG_COLOR = (0, 0, 0, 0)  # transparent background!

# ── SETUP ─────────────────────────────────────────────────────────
os.makedirs(FRAME_DIR, exist_ok=True)

# ── LOAD AUDIO & GET DURATION ────────────────────────────────────
print("Loading audio...")
data, rate = sf.read(AUDIO_PATH, dtype="float32")
mono = data.mean(axis=1) if data.ndim > 1 else data
audio_duration = len(mono) / rate
NUM_FRAMES = ceil(audio_duration * FPS)

# ── COMPUTE ENVELOPE ──────────────────────────────────────────────
print("Computing envelope...")
win_env  = int(0.05 * rate)
env_full = np.sqrt(np.convolve(mono**2, np.ones(win_env)/win_env, mode="same"))
env_full /= env_full.max()

# Sample envelope at each frame time
frame_times = np.linspace(0, audio_duration, NUM_FRAMES)
env_idx     = np.clip((frame_times * rate).astype(int), 0, len(env_full)-1)
env_vals    = env_full[env_idx]

# ── LOAD & RESIZE CLOUD IMAGE ─────────────────────────────────────
cloud_img = Image.open(CLOUD_PATH).convert("RGBA")
target_w = W // (GRID_COLS + 1)
target_h = H // (GRID_ROWS + 1)
cloud_img = cloud_img.resize((target_w, target_h), Image.LANCZOS)
cloud_w, cloud_h = cloud_img.size

# ── PRECOMPUTE GRID POSITIONS ─────────────────────────────────────
x_positions = np.linspace(W // (2*GRID_COLS), W - W // (2*GRID_COLS), GRID_COLS)
y_positions = np.linspace(H // (2*GRID_ROWS), H - H // (2*GRID_ROWS), GRID_ROWS)
grid_positions = [(int(x), int(y)) for y in y_positions for x in x_positions]

# ── GENERATE FRAMES ───────────────────────────────────────────────
print("Generating frames...")
for i in tqdm(range(NUM_FRAMES)):
    img = Image.new("RGBA", (W, H), BG_COLOR)
    bounce = np.sin(2 * np.pi * i / NUM_FRAMES)
    offset_y = int(bounce * BOUNCE_AMPLITUDE * env_vals[i])

    for x, y in grid_positions:
        img.paste(cloud_img, (x - cloud_w//2, y - cloud_h//2 + offset_y), mask=cloud_img)

    img.save(f"{FRAME_DIR}/frame_{i:04d}.png")

print(f"✅ Saved {NUM_FRAMES} frames to {FRAME_DIR}")

# ───────────────────────────────────────────────────────────────
# STEP 2: COMBINE FRAMES + AUDIO INTO VIDEO (SAFE VERSION)
# ───────────────────────────────────────────────────────────────
from moviepy.editor import ImageSequenceClip, AudioFileClip
import glob
import os

OUTPUT_VIDEO = "./final_output.mp4"

print("Combining frames + audio into video…")

# Filter only .png files
frame_files = sorted(glob.glob(os.path.join(FRAME_DIR, "*.png")))

# Load audio and match duration
audio = AudioFileClip(AUDIO_PATH)
clip  = ImageSequenceClip(frame_files, fps=FPS).subclip(0, audio.duration)
final = clip.set_audio(audio)

# Export video
final.write_videofile(OUTPUT_VIDEO, codec="libx264", audio_codec="aac")
print(f"✅ Video saved to {OUTPUT_VIDEO}")
