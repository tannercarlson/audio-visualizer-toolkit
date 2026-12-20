import soundfile as sf
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from PIL import Image

# ── CONFIG ───────────────────────────────────────────────────────────────────
AUDIO_PATH  = "./input.wav"
IMG_PATH    = "./image.png"
OUTPUT_MP4  = "./grid_animation_fixed.mp4"

TARGET_RATE = 48000    # Hz
DURATION    = 170      # seconds
FPS         = 25       # frames per second
WINDOW_SEC  = 2.0      # seconds of waveform window

BRAND_MAIN    = "#a8d5e2"
BRAND_ACCENTS = ["#d0e4f4", "#b1c2cf"]
# ──────────────────────────────────────────────────────────────────────────────

# ── LOAD & PREP AUDIO ─────────────────────────────────────────────────────────
data, rate = sf.read(AUDIO_PATH, dtype="float32")
if data.ndim > 1:
    left, right = data[:,0], data[:,1]
    mono = data.mean(axis=1)
else:
    mono = left = right = data

if rate != TARGET_RATE:
    mono  = sig.resample_poly(mono, TARGET_RATE, rate)
    left  = sig.resample_poly(left, TARGET_RATE, rate)
    right = sig.resample_poly(right, TARGET_RATE, rate)
    rate  = TARGET_RATE

n_samps = int(DURATION * rate)
if len(mono) < n_samps:
    mono  = np.tile(mono, int(np.ceil(n_samps/len(mono))))[:n_samps]
    left  = np.tile(left, int(np.ceil(n_samps/len(left))))[:n_samps]
    right = np.tile(right, int(np.ceil(n_samps/len(right))))[:n_samps]
else:
    mono  = mono[:n_samps]
    left  = left[:n_samps]
    right = right[:n_samps]
# ──────────────────────────────────────────────────────────────────────────────

# ── PRECOMPUTE METRICS ────────────────────────────────────────────────────────
win_env     = int(0.05 * rate)
hop_env     = int(rate / FPS)
env_full    = np.sqrt(np.convolve(mono**2, np.ones(win_env)/win_env, mode="same"))
env_full   /= env_full.max()

n_frames    = int(DURATION * FPS)
frame_times = np.linspace(0, DURATION, n_frames)
idxs_env    = np.clip((frame_times * rate).astype(int), 0, len(env_full)-1)
env_frames  = env_full[idxs_env]

win_fft   = 1024
hop_fft   = int(rate / FPS)
freqs     = np.fft.rfftfreq(win_fft, 1/rate)
spectra   = np.zeros((n_frames, len(freqs)))
centroids = np.zeros(n_frames)
pad       = np.pad(mono, (0, win_fft), mode='wrap')
for i in range(n_frames):
    idx = i * hop_fft
    chunk = pad[idx:idx+win_fft] * np.hanning(win_fft)
    S = np.abs(np.fft.rfft(chunk))
    spectra[i]   = S / (S.max() + 1e-6)
    centroids[i] = (freqs * S).sum() / (S.sum() + 1e-6) / (rate/2)

lr_rms = np.zeros((n_frames,2))
pad_l  = np.pad(left,  (0, win_env), mode='wrap')
pad_r  = np.pad(right, (0, win_env), mode='wrap')
for i in range(n_frames):
    idx = i * hop_env
    lr_rms[i,0] = np.sqrt((pad_l[idx:idx+win_env]**2).mean())
    lr_rms[i,1] = np.sqrt((pad_r[idx:idx+win_env]**2).mean())
lr_rms   /= (lr_rms.max(axis=0) + 1e-6)

t = np.arange(n_samps) / rate
# ──────────────────────────────────────────────────────────────────────────────

# ── LOAD IMAGE ───────────────────────────────────────────────────────────────
img    = Image.open(IMG_PATH)
im_arr = np.array(img)
h_img, w_img = im_arr.shape[:2]
# ──────────────────────────────────────────────────────────────────────────────

# ── SETUP FIGURE & AXES ───────────────────────────────────────────────────────
fig, axs = plt.subplots(3,3, figsize=(12,9))
for ax in axs.flatten():
    ax.axis('off')

# Waveform (mirrored)
ax_w1, ax_w2 = axs[0,0], axs[0,2]
line_w1, = ax_w1.plot([], [], color=BRAND_MAIN)
line_w2, = ax_w2.plot([], [], color=BRAND_MAIN)
ax_w1.set_xlim(0, WINDOW_SEC); ax_w1.set_ylim(mono.min(), mono.max())
ax_w2.set_xlim(0, WINDOW_SEC); ax_w2.set_ylim(mono.min(), mono.max())

# RMS Envelope (top center)
ax_env = axs[0,1]
line_env, = ax_env.plot([], [], color=BRAND_ACCENTS[0])
ax_env.set_xlim(0, DURATION); ax_env.set_ylim(0,1)

# L/R bars (mirrored)
ax_lr1, ax_lr2 = axs[1,0], axs[1,2]
bars_lr1 = ax_lr1.bar([0,1],[0,0], color=BRAND_ACCENTS, width=0.6)
bars_lr2 = ax_lr2.bar([0,1],[0,0], color=BRAND_ACCENTS, width=0.6)
ax_lr1.set_ylim(0,1); ax_lr2.set_ylim(0,1)

# Bouncing image (center)
ax_img = axs[1,1]
im_artist = ax_img.imshow(im_arr)
ax_img.set_xlim(0, w_img); ax_img.set_ylim(h_img, 0)

# Centroid bars (mirrored bottom)
ax_c1, ax_c2 = axs[2,0], axs[2,2]
bar_c1 = ax_c1.bar([0],[0], color=BRAND_MAIN, width=0.6)
bar_c2 = ax_c2.bar([0],[0], color=BRAND_MAIN, width=0.6)
ax_c1.set_ylim(0,1); ax_c2.set_ylim(0,1)

# Live spectrum (bottom center)
ax_spec = axs[2,1]
line_spec, = ax_spec.plot([], [], color=BRAND_ACCENTS[1])
ax_spec.set_xlim(freqs.min(), freqs.max()); ax_spec.set_ylim(0,1)
# ──────────────────────────────────────────────────────────────────────────────

# ── UPDATE FUNCTION ───────────────────────────────────────────────────────────
def update(i):
    # scrolling waveform
    t0 = frame_times[i]
    mask = (t >= t0) & (t < t0 + WINDOW_SEC)
    x = t[mask] - t0; y = mono[mask]
    line_w1.set_data(x, y); line_w2.set_data(x, y)

    # RMS envelope
    line_env.set_data(frame_times[:i], env_frames[:i])

    # L/R bars
    for bar, val in zip(bars_lr1, lr_rms[i]): bar.set_height(val)
    for bar, val in zip(bars_lr2, lr_rms[i]): bar.set_height(val)

    # bouncing image
    z = 0.9 + 0.2 * env_frames[i]
    nw, nh = w_img * z, h_img * z
    x0, y0 = (w_img - nw) / 2, (h_img - nh) / 2
    im_artist.set_extent([x0, x0+nw, y0+nh, y0])

    # centroid bars
    bar_c1[0].set_height(centroids[i])
    bar_c2[0].set_height(centroids[i])

    # live spectrum
    line_spec.set_data(freqs, spectra[i])

    return (
        line_w1, line_w2, line_env,
        *bars_lr1, *bars_lr2,
        im_artist,
        bar_c1[0], bar_c2[0],
        line_spec
    )

# ── ANIMATE & SAVE ────────────────────────────────────────────────────────────
ani = FuncAnimation(fig, update, frames=n_frames, blit=True, interval=1000/FPS)
writer = FFMpegWriter(fps=FPS, codec='h264', bitrate=4000)
ani.save(OUTPUT_MP4, writer=writer)
print("✅ Finished 3×3 animated grid →", OUTPUT_MP4)
