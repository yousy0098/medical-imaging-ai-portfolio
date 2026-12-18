"""Generate paired MRI-like contrasts with one independent phantom per case."""

import numpy as np
import torch


def make_case(case_id, size=80):
    """Return normalized [2,H,W] images, a binary [H,W] mask and the case type."""
    rng = np.random.default_rng(case_id)
    y, x = np.mgrid[-1 : 1 : complex(size), -1 : 1 : complex(size)]
    x = x + rng.uniform(-0.06, 0.06)
    radius = (x / 0.82) ** 2 + (y / 0.92) ** 2
    brain = radius < 1
    ventricles = ((abs(x) - 0.12) / 0.075) ** 2 + (y / 0.21) ** 2 < 1
    texture = np.sin(24 * x + 3 * np.sin(12 * y)) * np.cos(20 * y)
    base = 0.48 + 0.09 * (radius < 0.64) + 0.045 * texture
    images = np.stack([base - 0.24 * ventricles, 1 - base - 0.14 * ventricles])

    # Vary position independently of the target size. A bright distractor in
    # channel two prevents every high-intensity pixel from being a tumor.
    cx = rng.choice([-1, 1]) * rng.uniform(0.22, 0.47)
    cy = rng.uniform(-0.4, 0.4)
    images[1] += 0.32 * np.exp(-((x + cx) ** 2 + (y + cy) ** 2) / 0.014)
    kind = ("negative", "small", "typical", "typical", "faint")[case_id % 5]
    scale = 0.075 if kind == "small" else rng.uniform(0.13, 0.21)
    distance = np.hypot(x - cx, (y - cy) * 1.2) / scale
    boundary = 1 + 0.13 * np.sin(4 * np.arctan2(y - cy, x - cx))
    mask = (distance < boundary) & brain & (kind != "negative")
    if kind != "negative":
        strength = 0.12 if kind == "faint" else 0.35
        images[0] += strength * mask
        images[1] += strength * np.exp(-0.45 * distance**2)
    images *= 1 + rng.uniform(-0.18, 0.18) * x
    images += rng.normal(0, 0.055, images.shape)
    # Background is known from the synthetic field of view, never from the tumor mask.
    images[:, ~brain] = 0
    for channel in images:
        pixels = channel[brain]
        channel[brain] = (pixels - pixels.mean()) / max(pixels.std(), 1e-6)
    return torch.tensor(images, dtype=torch.float32), torch.tensor(mask), kind


def plan_training(cases):
    """Use a small CPU pixel budget instead of the full nnU-Net memory planner."""
    side = int(np.median([image.shape[-1] for image, _, _ in cases]))
    fraction = float(np.mean([mask.float().mean().item() for _, mask, _ in cases]))
    patch = min(64, max(16, round(side * 0.6 / 8) * 8))
    return {
        "median_side": side,
        "tumor_fraction": fraction,
        "patch": patch,
        "batch": max(2, 18432 // patch**2),
        "foreground_probability": 0.5 if fraction < 0.05 else 0.25,
    }


def sample_batch(cases, plan, rng):
    """Crop image and label together. Negative cases always use random crops."""
    side = plan["patch"]
    images, masks = [], []
    for i in rng.integers(len(cases), size=plan["batch"]):
        image, mask, _ = cases[i]
        limit = mask.shape[0] - side
        if mask.any() and rng.random() < plan["foreground_probability"]:
            points = mask.nonzero().numpy()
            point = points[rng.integers(len(points))]
            top, left = np.clip(point - rng.integers(side, size=2), 0, limit)
        else:
            top, left = rng.integers(limit + 1, size=2)
        crop = image[:, top : top + side, left : left + side]
        label = mask[top : top + side, left : left + side]
        if rng.random() < 0.5:
            crop, label = crop.flip(-1), label.flip(-1)
        images.append(crop)
        masks.append(label)
    return torch.stack(images), torch.stack(masks).long()
