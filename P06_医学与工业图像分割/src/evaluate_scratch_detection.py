"""Measure part detection and pixel localization separately under varied lighting."""

import numpy as np

from experiment_utils import out, table
from mri_utils import save_panels
from scratch_detection import detect


def main() -> None:
    rows = []
    for part in range(8):
        truth = np.zeros((64, 64), bool)
        if part % 2:
            truth[16 + part, 10:48] = True
        light = [0.25, 0.05, 0.7, 0.35][part // 2]
        image = (
            light
            + 0.55 * truth
            + np.random.default_rng(part).normal(0, 0.04, truth.shape)
        )
        pred = detect(image)
        union = (pred | truth).sum()
        rows.append(
            dict(
                part=part,
                light=light,
                present=truth.any(),
                detected=pred.any(),
                false_pixels=(pred & ~truth).sum(),
                missed_pixels=(truth & ~pred).sum(),
                iou=(pred & truth).sum() / union if union else 1.0,
            )
        )
        save_panels(
            out / f"part{part}.png",
            [("Input", image), ("Truth", truth), ("Prediction", pred)],
        )
    table("inspection", rows)


if __name__ == "__main__":
    main()
