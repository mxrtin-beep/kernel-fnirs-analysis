"""Brightness, color, sharpness and motion time courses of the Inscapes film, at 2 Hz.

Frames are read at 160 x 125 and 12.5 fps. Motion energy follows the idea in Nishimoto
et al. (2011): quadrature pairs of spatiotemporal Gabor filters on luminance, squared,
summed and log-compressed. Because fNIRS resolves only seconds and centimetres, the
filter bank is small and energy is pooled over the frame rather than kept per location.
"""
import subprocess

import numpy as np

from . import dataset

W, H, FPS, FS = 160, 125, 12.5, 2.0
OUT = dataset.DATA / "features.npz"
SPATIAL = (0.04, 0.08, 0.16)      # cycles per pixel
TEMPORAL = (0.0, 2.0, 4.0)        # Hz
ANGLES = np.arange(0, 180, 45)


def frames():
    cmd = ["ffmpeg", "-v", "error", "-i", str(dataset.fetch_film()), "-vf",
           f"fps={FPS},scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def lab(rgb):
    """sRGB (uint8) to CIE L*a*b*."""
    c = rgb.astype(np.float32) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192],
                        [0.1805, 0.0722, 0.9505]], np.float32)
    xyz /= np.array([0.9505, 1.0, 1.089], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


def motion_energy(lum):
    """log(1 + energy) per filter, one value per frame (frames x filters).

    Energy is summed over the whole image, so by Parseval's theorem it can be computed
    from the Fourier transform of each frame without transforming back.
    """
    shape = (H + 32, W + 32)
    spectra = np.concatenate([
        np.fft.fft2(part - part.mean((1, 2), keepdims=True), s=shape).astype(np.complex64)
        for part in np.array_split(lum, 40)])
    weights = {}
    for sf in SPATIAL:
        half = int(round(1.0 / sf))
        y, x = np.mgrid[-half:half + 1, -half:half + 1]
        env = np.exp(-(x**2 + y**2) / (2 * (0.45 / sf) ** 2))
        for ang in ANGLES:
            u = x * np.cos(np.radians(ang)) + y * np.sin(np.radians(ang))
            gabor = env * np.exp(2j * np.pi * sf * u)
            gabor -= env * gabor.sum() / env.sum()
            weights[f"sf{sf}_or{ang}"] = np.abs(np.fft.fft2(gabor, s=shape)).ravel() ** 2
    spatial = np.stack(list(weights.values()), 1).astype(np.float32) / (H * W * shape[0] * shape[1])
    tau = np.arange(-4, 5) / FPS
    window = np.exp(-tau**2 / (2 * 0.12**2))
    names, out = [], []
    for tf in sorted({s * t for t in TEMPORAL for s in (1, -1)}):
        k = window * np.exp(2j * np.pi * tf * tau)
        if tf:
            k -= window * k.sum() / window.sum()
        k = (k / np.abs(k).sum()).astype(np.complex64)
        energy = np.empty((len(lum), spatial.shape[1]))
        for i in range(len(lum)):
            near = np.clip(np.arange(i - 4, i + 5), 0, len(lum) - 1)
            resp = np.tensordot(k[::-1], spectra[near], axes=1).ravel()
            energy[i] = (resp.real**2 + resp.imag**2) @ spatial
        names += [f"{w}_tf{tf}" for w in weights]
        out.append(np.log1p(energy))
    return names, np.concatenate(out, 1)


def to_grid(x):
    """Mean over each half-second sample centred on the 2 Hz grid."""
    t = np.arange(len(x)) / FPS
    grid = np.arange(0, t[-1], 1 / FS)
    return np.stack([x[np.abs(t - g) <= 0.25].mean(0) for g in grid])


def main():
    rgb = frames()
    labs = np.concatenate([lab(rgb[i:i + 250]) for i in range(0, len(rgb), 250)])
    lum = labs[..., 0]
    change = np.concatenate([[0], np.abs(np.diff(lum, axis=0)).mean((1, 2))])
    sharp = []                                  # mean local gradient relative to brightness
    for part in np.array_split(lum, 40):
        gy, gx = np.gradient(part, axis=(1, 2))
        sharp.append(np.hypot(gx, gy).mean((1, 2)) / (part.mean((1, 2)) + 1))
    names, energy = motion_energy(lum)
    moving = [i for i, n in enumerate(names) if not n.endswith(("tf0.0", "tf-0.0"))]
    chroma = np.hypot(labs[..., 1], labs[..., 2])
    np.savez(OUT, fs=FS,
             brightness=to_grid(lum.mean((1, 2))[:, None]),
             color=to_grid(np.column_stack([labs[..., 1].mean((1, 2)), labs[..., 2].mean((1, 2)),
                                            chroma.mean((1, 2))])),
             motion=to_grid(energy[:, moving]),
             contrast=to_grid(energy[:, [i for i in range(len(names)) if i not in moving]]),
             sharpness=to_grid(np.concatenate(sharp)[:, None]),
             frame_change=to_grid(change[:, None]))


if __name__ == "__main__":
    main()
