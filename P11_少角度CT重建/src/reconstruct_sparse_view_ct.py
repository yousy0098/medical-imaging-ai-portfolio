"""Simulate parallel beams and filtered backprojection with unit pixel and detector pitch."""

import numpy as np

from experiment_utils import out, table
from mri_utils import nrmse, phantom, save_panels


def main() -> None:
    ref = abs(phantom(11)).astype(float)
    y, x = np.indices(ref.shape) - 31.5
    bins = np.arange(96)
    rows = []
    for count in [12, 36, 180]:
        image = np.zeros_like(ref)
        projections = []
        for theta in np.linspace(0, np.pi, count, endpoint=False):
            # Split mass between adjacent bins using the same linear weights as backprojection.
            pos = (x * np.cos(theta) + y * np.sin(theta) + 47.5).ravel()
            left = pos.astype(int)
            frac = pos - left
            line = np.bincount(left, ref.ravel() * (1 - frac), minlength=96)
            line += np.bincount(left + 1, ref.ravel() * frac, minlength=96)
            projections.append(line)
            # Pad to reduce wraparound. The ramp compensates for overrepresented low frequencies.
            ramp = np.abs(np.fft.rfftfreq(192))
            filtered = np.fft.irfft(np.fft.rfft(line, 192) * ramp)[:96]
            image += np.interp(pos, bins, filtered).reshape(ref.shape) * np.pi / count
        sino = np.stack(projections)
        np.save(out / f"sino{count}.npy", sino)
        save_panels(
            out / f"fbp{count}.png",
            [
                ("Reference", ref),
                ("Sinogram", sino / sino.max()),
                ("FBP", image),
                ("Error x3", 3 * abs(image - ref)),
            ],
        )
        rows.append(dict(angles=count, nrmse=nrmse(image, ref)))
    table("angles", rows)


if __name__ == "__main__":
    main()
