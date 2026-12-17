"""Compare the residual CNN and a mean filter on the same held-out objects."""

import sys

import torch

from experiment_utils import report
from mri_reconstruction_cnn import main as train_cnn
from mri_reconstruction_cnn import make_dataset, to_complex


def mean_complex_nrmse(channels, reference):
    """Average the relative complex error per object, not per pixel."""
    error = torch.linalg.vector_norm(to_complex(channels) - reference, dim=(-2, -1))
    scale = torch.linalg.vector_norm(reference, dim=(-2, -1))
    return (error / scale).mean().item()


def main() -> None:
    train_cnn(sys.argv[1:] or ["--epochs", "2", "--train-count", "64"])
    initial, target, _, _ = make_dataset(2000, 48).tensors
    # Smooth the real and imaginary channels separately with zero padding.
    smooth = torch.nn.functional.avg_pool2d(initial, 3, stride=1, padding=1)
    truth = to_complex(target)
    report(
        zero_filled=mean_complex_nrmse(initial, truth),
        mean_filter=mean_complex_nrmse(smooth, truth),
    )


if __name__ == "__main__":
    main()
