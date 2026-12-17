"""Encode an [H, W] image using coil maps and measurements of shape [C, H, W]."""

import numpy as np

from mri_utils import fft2c, ifft2c


def coils(n):
    """Simulate eight complex sensitivity maps on an n-by-n grid."""
    y, x = np.mgrid[-1 : 1 : complex(n), -1 : 1 : complex(n)]
    angles = np.arange(8)[:, None, None] * np.pi / 4
    dx, dy = x - np.cos(angles), y - np.sin(angles)
    maps = np.exp(-2 * (dx**2 + dy**2) + 1j * (dx - dy))
    # Unit coil energy at each pixel makes fully sampled RSS equal to the image magnitude.
    return maps / np.linalg.norm(maps, axis=0)


class Encoding:
    def __init__(self, maps, mask):
        self.maps = maps
        self.mask = mask

    def forward(self, image):
        return self.mask * fft2c(self.maps * image)

    def adjoint(self, data):
        # Reverse the operations and conjugate the maps. The real binary mask is self-adjoint.
        return (self.maps.conj() * ifft2c(self.mask * data)).sum(axis=0)

    def normal(self, image):
        """Apply the regularized normal operator A* A + 0.001 I."""
        return self.adjoint(self.forward(image)) + 0.001 * image
