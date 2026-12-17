"""Deblur with conjugate gradients using a symmetric kernel and periodic boundaries."""

import numpy as np

from experiment_utils import cg, out, report
from mri_utils import nrmse, phantom, save_panels


def blur(x):
    neighbors = [np.roll(x, shift, axis) for axis in (0, 1) for shift in (-1, 1)]
    return (4 * x + sum(neighbors)) / 8


def main() -> None:
    ref = abs(phantom(5)).astype(float)
    data = blur(ref) + np.random.default_rng(5).normal(0, 0.02, ref.shape)
    panels = [("Observed", data)]
    scores = {}
    for weight in [1e-5, 0.01, 0.2]:
        # The normal equation for squared error with an L2 penalty is (B*B + lambda I)x = B*y.
        image, history = cg(lambda x: blur(blur(x)) + weight * x, blur(data), steps=150)
        panels.append((f"lambda={weight}", image))
        scores[str(weight)] = dict(nrmse=nrmse(image, ref), residual=history[-1])
    save_panels(out / "blur.png", panels)
    report(**scores)


if __name__ == "__main__":
    main()
