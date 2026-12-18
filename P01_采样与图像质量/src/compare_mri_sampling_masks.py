"""Compare objects and masks at a fixed budget of 32 phase-encoding lines."""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from experiment_utils import out, table
from mri_utils import fft2c, ifft2c, mask, nrmse, phantom, save_panels


def main() -> None:
    n = 128
    rows = np.arange(n)
    masks = {
        "uniform": rows % 4 == 0,
        "central": (rows >= 48) & (rows < 80),
        "mixed": mask(42, n, 4)[:, 0],
    }
    # Horizontal bars vary along y on the left. Vertical bars vary along x on the right.
    target = np.zeros((n, n))
    for i, width in enumerate([1, 2, 4]):
        stripe = np.arange(32) // width % 2
        y = 8 + i * 40
        target[y : y + 32, 16:48] = stripe[:, None]
        target[y : y + 32, 80:112] = stripe

    canvas = Image.new("L", (n, n))
    ImageDraw.Draw(canvas).text((10, 44), "MRI 42", fill=255, font_size=30)


    # uniform_line = rows % 4==0
    # uniform_mask = np.broadcast_to(uniform_line[:, None], (n, n))
    # plt.figure(figsize=(6, 6))
    # plt.imshow(uniform_mask, cmap="gray")
    # plt.title("Uniform mask (every 4th line)")
    # plt.axis('off')
    # plt.show()

    # imgs = phantom(5, n)
    # imgs_k = fft2c(imgs)
    # imgs_k_mask = imgs_k * uniform_mask
    # imgs_mask = ifft2c(imgs_k_mask)

    # fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    # panels = [
    #     ("Phantom image", abs(imgs)),
    #     ("k-space (log)", np.log1p(abs(imgs_k))),
    #     ("Masked k-space (log)", np.log1p(abs(imgs_k_mask))),
    #     ("Reconstructed image", abs(imgs_mask)),
    # ]

    # for ax, (title, img) in zip(axes, panels):
    #     ax.imshow(img, cmap="gray")
    #     ax.set_title(title)
    #     ax.axis("off")

    # plt.tight_layout()
    # plt.show()

    scores, profiles = [], []
    for label, lines in masks.items():
        assert lines.sum() == 32
        m = np.broadcast_to(lines[:, None], target.shape)
        psf = abs(ifft2c(m))[:, n // 2]
        profiles.extend(
            dict(mask=label, offset=j - 64, amplitude=v / psf.max())
            for j, v in enumerate(psf)
        )
        for name, x in [
            ("original", phantom(7, n)),
            ("new", phantom(15, n)),
            ("bars", target),
            ("text", np.asarray(canvas) / 255),
        ]:
            recon = abs(ifft2c(m * fft2c(x)))
            row = dict(mask=label, object=name, nrmse=nrmse(recon, abs(x)))
            # Exclude four pixels at each boundary to reduce edge bias in peak-to-valley contrast.
            for i, width in enumerate([1, 2, 4]):
                y = 12 + i * 40
                row[f"H{width}"] = (
                    np.ptp(recon[y : y + 24, 32]) if name == "bars" else ""
                )
                row[f"V{width}"] = (
                    np.ptp(recon[y + 12, 84:108]) if name == "bars" else ""
                )
            scores.append(row)
            save_panels(
                out / f"{name}_{label}.png",
                [
                    ("Reference", abs(x)),
                    (label, recon),
                    ("Error x3", 3 * abs(recon - abs(x))),
                    ("Mask", m),
                ],
            )
    table("quality", scores)
    table("psf", profiles)


if __name__ == "__main__":
    main()
