"""Detect bright horizontal scratches in normalized grayscale images."""

import numpy as np


def detect(image, threshold=0.65):
    # Keep the center of each horizontal run of three hits. Padding prevents edge wraparound.
    hit = np.pad(image > threshold, ((0, 0), (1, 1)))
    return hit[:, :-2] & hit[:, 1:-1] & hit[:, 2:]
