"""Evaluate a multicoil CNN before and after one data consistency step."""

import numpy as np
import torch

from experiment_utils import cg, out, table
from mri_reconstruction_cnn import SmallCNN, to_channels, to_complex
from mri_utils import mask, nrmse, phantom, save_panels
from multicoil_encoding import Encoding, coils


def case(seed, maps, uniform=False):
    """Return the operator, reference, measurements and adjoint initialization."""
    m = mask(seed + 42)
    if uniform:
        m[:] = 0
        m[::4] = 1
    op = Encoding(maps, m)
    x = phantom(seed)
    y = op.forward(x)
    return op, x, y, op.adjoint(y)


def channels(images):
    return to_channels(torch.tensor(np.stack(images), dtype=torch.complex64))


def main() -> None:
    torch.manual_seed(7)
    torch.set_num_threads(2)
    maps = coils(64)
    # Reuse the P02 architecture but train new weights on multicoil adjoint images.
    training = [case(i, maps) for i in range(32)]
    initial = channels([item[3] for item in training])
    truth = channels([item[1] for item in training])
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for step in range(12):
        loss = (model(initial) - truth).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    rows = []
    model.eval()
    for uniform in [False, True]:
        for seed in range(2000, 2004):
            op, x, y, z = case(seed, maps, uniform)
            with torch.no_grad():
                cnn = to_complex(model(channels([z])))[0].numpy()
            # Normalized maps bound the operator norm by one. A unit step can still leave image error.
            dc = cnn - op.adjoint(op.forward(cnn) - y)
            cg_image, _ = cg(op.normal, z)
            panels = [("Reference", abs(x))]
            for method, image in [
                ("Adjoint", z),
                ("CG", cg_image),
                ("CNN", cnn),
                ("CNN+DC", dc),
            ]:
                rows.append(
                    dict(
                        seed=seed,
                        uniform=uniform,
                        method=method,
                        complex_nrmse=nrmse(image, x),
                        measurement=nrmse(op.forward(image), y),
                    )
                )
                panels.append((method, abs(image)))
            if seed == 2000:
                save_panels(out / f"uniform_{uniform}.png", panels)
    table("ablation", rows)


if __name__ == "__main__":
    main()
