"""Search four rotations about z and estimate integer shifts by phase correlation."""

from time import perf_counter

import numpy as np

from experiment_utils import out, report
from mri_utils import save_panels


def main() -> None:
    z, y, x = np.indices((32, 64, 64))
    fixed = np.exp(-((z - 12) ** 2 / 20 + (y - 24) ** 2 / 70 + (x - 31) ** 2 / 30))
    fixed += 0.7 * np.exp(
        -((z - 20) ** 2 / 9 + (y - 39) ** 2 / 16 + (x - 45) ** 2 / 25)
    )
    axes = (1, 2)
    moving = np.roll(np.rot90(fixed, 1, axes), (2, -3, 5), (0, 1, 2))
    spacing = np.array(
        [2.0, 1.0, 1.0]
    )  # Spacing in millimeters (z, y, x), with zero origin and identity orientation.
    start = perf_counter()
    best = np.inf
    for turns in range(4):
        rotated = np.rot90(moving, turns, axes)
        cross = np.fft.fftn(fixed) * np.fft.fftn(rotated).conj()
        corr = np.fft.ifftn(cross / np.maximum(abs(cross), 1e-10)).real
        peak = np.array(np.unravel_index(corr.argmax(), corr.shape))
        # Unwrap negative shifts after rotation. Negating the injected shift alone is insufficient.
        shift = np.where(peak > np.array(corr.shape) // 2, peak - corr.shape, peak)
        candidate = np.roll(rotated, shift, (0, 1, 2))
        error = np.linalg.norm(candidate - fixed)
        if error < best:
            best, aligned, rotation, displacement = error, candidate, turns, shift
    elapsed = perf_counter() - start
    roi = fixed > 0.45
    report(
        turns=rotation,
        shift_mm=(spacing * displacement).tolist(),
        error=best,
        seconds=elapsed,
        roi_means=[float(v[roi].mean()) for v in (fixed, moving, aligned)],
    )
    save_panels(
        out / "registration.png",
        [
            (name, v.max(axis=0))
            for name, v in [
                ("Fixed", fixed),
                ("Moving", moving),
                ("Aligned", aligned),
                ("Before error", abs(moving - fixed)),
                ("After error", abs(aligned - fixed)),
            ]
        ],
    )


if __name__ == "__main__":
    main()
