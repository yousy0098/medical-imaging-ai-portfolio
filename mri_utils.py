"""NumPy-only MRI operators, synthetic objects, and image output."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent


def fft2c(x):
    # The center of k-space is at the center of the array. Unitary normalization.
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


def ifft2c(k):
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


def phantom(seed, size=64):
    """A smooth complex object, not a real patient MRI or a Bloch simulation."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1 : 1 : complex(size), -1 : 1 : complex(size)]
    image = np.zeros((size, size), dtype=np.float32)
    shapes = [(0.0, 0.0, 0.70, 0.86, 0.5), (0.0, 0.03, 0.57, 0.72, 0.25)]
    for _ in range(rng.integers(5, 10)):
        shapes.append(
            (
                rng.uniform(-0.4, 0.4),
                rng.uniform(-0.5, 0.5),
                rng.uniform(0.06, 0.24),
                rng.uniform(0.07, 0.28),
                rng.uniform(-0.18, 0.4),
            )
        )
    angle = rng.uniform(-0.25, 0.25)
    for cx, cy, rx, ry, intensity in shapes:
        u = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
        v = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
        radius = (u / rx) ** 2 + (v / ry) ** 2
        image += intensity * 0.5 * (1.0 - np.tanh((radius - 1.0) / 0.06))
    image = np.maximum(image, 0.0)
    image /= max(float(image.max()), 1e-8)
    phase = rng.uniform(-0.7, 0.7) * xx + rng.uniform(-0.7, 0.7) * yy
    return (image * np.exp(1j * phase)).astype(np.complex64)


def mask(seed, size=64, acceleration=4):
    """Acquire entire readout rows: exactly size/acceleration PE lines."""
    count = max(1, size // acceleration)
    center = min(count, max(2, size // 10))
    rows = np.zeros(size, dtype=bool)
    start = (size - center) // 2
    rows[start : start + center] = True
    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(~rows)
    rows[rng.choice(candidates, count - center, replace=False)] = True
    return np.broadcast_to(rows[:, None], (size, size)).copy().astype(np.float32)


def encode(x, m):
    return m * fft2c(x)


def project_dc(prediction, measured, m):
    # Exact projection only for this noiseless single-coil Cartesian example.
    return ifft2c(m * measured + (1.0 - m) * fft2c(prediction))


def nrmse(prediction, target):
    return float(
        np.linalg.norm(prediction - target) / max(np.linalg.norm(target), 1e-12)
    )


def save_panels(path, panels):
    """Each panel is (English title, 2D array with display range [0, 1])."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tile = 256
    canvas = Image.new("RGB", (tile * len(panels), tile + 45), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, values) in enumerate(panels):
        pixels = (255 * np.clip(values, 0.0, 1.0)).astype(np.uint8)
        im = Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST)
        canvas.paste(im.convert("RGB"), (index * tile, 45))
        draw.text((index * tile + 8, 12), title, fill="black")
    canvas.save(path)


def log_kspace(k):
    display = np.log1p(np.abs(k))
    return display / max(float(display.max()), 1e-12)


def save_loss_curve(path, history):
    """Small static scientific plot without adding a plotting dependency."""
    canvas = Image.new("RGB", (720, 420), "white")
    draw = ImageDraw.Draw(canvas)
    left, top, width, height = 75, 50, 600, 300
    ymax = max(max(row["train_mse"], row["val_mse"]) for row in history) * 1.1
    ymax = max(ymax, 1e-12)
    draw.text(
        (75, 15), "Training / validation MSE (real + imaginary channels)", fill="black"
    )
    for index in range(6):
        value = ymax * index / 5
        yy = top + height - height * index / 5
        draw.line((left, yy, left + width, yy), fill="#dddddd")
        draw.text((8, yy - 5), f"{value:.4f}", fill="black")
    draw.line(
        (left, top, left, top + height, left + width, top + height),
        fill="black",
        width=2,
    )
    for key, color, offset in [
        ("train_mse", "#2563eb", 0),
        ("val_mse", "#dc2626", 180),
    ]:
        points = [
            (
                left + width * i / max(len(history) - 1, 1),
                top + height - height * row[key] / ymax,
            )
            for i, row in enumerate(history)
        ]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for xx, yy in points:
            draw.ellipse((xx - 2, yy - 2, xx + 2, yy + 2), fill=color)
        draw.text((left + offset, 392), key, fill=color)
    draw.text((left, 365), "1", fill="black")
    draw.text((left + width - 20, 365), str(len(history)), fill="black")
    draw.text((350, 365), "Epoch", fill="black")
    canvas.save(path)
