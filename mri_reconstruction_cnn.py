"""Train a residual CNN and restore the measured single-coil k-space samples."""

import argparse
import csv
import json
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mri_utils import fft2c as numpy_fft2c
from mri_utils import mask, phantom, save_loss_curve, save_panels
from run import projects

OUT = projects["P02"] / "outputs"


def fft2c(x):
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )


def ifft2c(k):
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def to_channels(x):
    # Complex [B,H,W] -> real [B,2,H,W]. Channel 0=real, 1=imaginary.
    return torch.stack((x.real, x.imag), dim=1)


def to_complex(x):
    return torch.complex(x[:, 0], x[:, 1])


def data_consistency(prediction, measured, m):
    k_pred = fft2c(to_complex(prediction))
    # Keep measured lines intact and fill only missing lines in this noiseless single-coil case.
    k_corrected = m * measured + (1.0 - m) * k_pred
    return to_channels(ifft2c(k_corrected))


class SmallCNN(nn.Module):
    """Predict a complex correction with dilated convolutions and an identity skip."""

    def __init__(self):
        super().__init__()
        self.correction = nn.Sequential(
            nn.Conv2d(2, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=4, dilation=4),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 2, 3, padding=1),
        )
        # Start from the zero-filled baseline, learn a correction.
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x_zf):
        return x_zf + self.correction(x_zf)


def make_dataset(start_seed, count, acceleration=4):
    images = torch.from_numpy(np.stack([phantom(start_seed + i) for i in range(count)]))
    masks = torch.from_numpy(
        np.stack(
            [
                mask(start_seed + i + 100000, acceleration=acceleration)
                for i in range(count)
            ]
        )
    )
    measured = masks * fft2c(images)
    initial = to_channels(ifft2c(measured))
    return TensorDataset(initial, to_channels(images), measured, masks)


@torch.no_grad()
def validation_loss(model, loader):
    total = 0.0
    model.eval()
    for initial, target, _, _ in loader:
        total += ((model(initial) - target) ** 2).mean().item() * len(initial)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, dataset):
    model.eval()
    values = {name: [] for name in ("zero_filled", "cnn", "cnn_dc")}
    magnitude_values = {name: [] for name in values}
    residuals = {name: [] for name in values}
    example = None
    for initial, target, measured, m in DataLoader(dataset, batch_size=16):
        predicted = model(initial)
        corrected = data_consistency(predicted, measured, m)
        outputs = {"zero_filled": initial, "cnn": predicted, "cnn_dc": corrected}
        reference = to_complex(target)
        for name, output in outputs.items():
            complex_image = to_complex(output)
            axes = (-2, -1)
            error = torch.linalg.vector_norm(complex_image - reference, dim=axes)
            scale = torch.linalg.vector_norm(reference, dim=axes)
            mag_error = torch.linalg.vector_norm(
                complex_image.abs() - reference.abs(), dim=axes
            )
            residual = torch.linalg.vector_norm(
                m * fft2c(complex_image) - measured, dim=axes
            )
            y_norm = torch.linalg.vector_norm(measured, dim=axes)
            values[name].extend((error / scale).tolist())
            magnitude_values[name].extend((mag_error / scale).tolist())
            residuals[name].extend((residual / y_norm).tolist())
        if example is None:
            example = [reference[0].numpy()] + [
                to_complex(o)[0].numpy() for o in outputs.values()
            ]
    assert max(residuals["cnn_dc"]) < 1e-5
    # Orthogonal projection cannot increase complex L2 error in this noiseless setup.
    assert np.all(np.array(values["cnn_dc"]) <= np.array(values["cnn"]) + 1e-6)
    summary = {
        name: {
            "mean_complex_nrmse": float(np.mean(values[name])),
            "std_complex_nrmse": float(np.std(values[name])),
            "mean_magnitude_nrmse": float(np.mean(magnitude_values[name])),
            "mean_relative_data_residual": float(np.mean(residuals[name])),
        }
        for name in values
    }
    return summary, example


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--train-count", type=int, default=256)
    args = parser.parse_args(argv)
    if args.epochs < 1 or not 1 <= args.train_count <= 1000:
        parser.error("epochs >= 1 and 1 <= train-count <= 1000 required")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    # Seeds identify separate synthetic objects; no train/validation/test overlap.
    train = make_dataset(0, args.train_count)
    validation = make_dataset(1000, 48)
    test = make_dataset(2000, 48)
    loader = DataLoader(
        train, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(42)
    )
    val_loader = DataLoader(validation, batch_size=16)
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    initial_val = validation_loss(model, val_loader)
    best = initial_val
    best_epoch = 0
    checkpoint = OUT / "small_cnn.pt"
    torch.save(model.state_dict(), checkpoint)
    began = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for initial, target, _, _ in loader:
            prediction = model(
                initial
            )  # Learn an image residual using separate real and imaginary channels.
            loss = ((prediction - target) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(initial)
        val = validation_loss(model, val_loader)
        history.append(
            {"epoch": epoch, "train_mse": total / len(train), "val_mse": val}
        )
        if val < best:
            best, best_epoch = val, epoch
            torch.save(model.state_dict(), checkpoint)
        print(
            f"epoch {epoch:02d}/{args.epochs}: train_mse={total / len(train):.6f}, "
            f"val_mse={val:.6f}",
            flush=True,
        )
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    stats, example = evaluate(model, test)
    # Extra controlled sampling change: same test objects, R=6 instead of R=4.
    shifted, _ = evaluate(model, make_dataset(2000, 48, acceleration=6))
    probe = torch.from_numpy(phantom(77))[None]
    fft_error = float(np.max(np.abs(fft2c(probe).numpy() - numpy_fft2c(probe.numpy()))))
    assert fft_error < 1e-5
    report = {
        "data": "synthetic complex ellipses; noiseless single-coil Cartesian",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device": "cpu",
        "seed": 42,
        "train_count": len(train),
        "validation_count": 48,
        "test_count": 48,
        "train_seed_range": [0, len(train) - 1],
        "validation_seed_range": [1000, 1047],
        "test_seed_range": [2000, 2047],
        "epochs": args.epochs,
        "best_validation_epoch": best_epoch,
        "initial_validation_mse": initial_val,
        "best_validation_mse": best,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "elapsed_seconds": time.perf_counter() - began,
        "numpy_torch_fft_max_error": fft_error,
        "test_R4": stats,
        "sampling_change_R6_actual_6_4": shifted,
    }
    (OUT / "03_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUT / "03_training.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_mse", "val_mse"])
        writer.writeheader()
        writer.writerows(history)
    ref, zf, cnn, dc = example
    save_loss_curve(OUT / "03_loss_curve.png", history)
    save_panels(
        OUT / "03_comparison.png",
        [
            ("Synthetic reference", abs(ref)),
            ("Zero-filled", abs(zf)),
            ("Small CNN", abs(cnn)),
            ("CNN + data consistency", abs(dc)),
            ("DC magnitude error (x4)", 4 * abs(abs(dc) - abs(ref))),
        ],
    )
    print(json.dumps(report, indent=2))
    print("Saved:", OUT / "03_comparison.png")


if __name__ == "__main__":
    main()
