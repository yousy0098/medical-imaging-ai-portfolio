"""Compare zero-filled RSS with L2-regularized CG-SENSE on identical measurements."""

from time import perf_counter

import numpy as np

from experiment_utils import cg, out, report, table
from mri_utils import fft2c, ifft2c, mask, nrmse, phantom, save_panels
from multicoil_encoding import Encoding, coils


def ssim(a, b):
    """Average SSIM over disjoint 8x8 blocks with unit data range and population variances."""

    def blocks(x):
        height, width = x.shape
        tiles = x.reshape(height // 8, 8, width // 8, 8)
        return tiles.transpose(0, 2, 1, 3).reshape(-1, 64)

    x, y = blocks(a), blocks(b)
    u, v = x.mean(1), y.mean(1)
    luminance = (2 * u * v + 0.01**2) / (u * u + v * v + 0.01**2)
    covariance = (x * y).mean(1) - u * v
    return np.mean(
        luminance * (2 * covariance + 0.03**2) / (x.var(1) + y.var(1) + 0.03**2)
    )


def check_adjoint(op, x, data, seed):
    # Probe unsampled lines too, so a missing mask in the adjoint cannot pass unnoticed.
    rng = np.random.default_rng(seed)
    probe = rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape)
    np.testing.assert_allclose(
        np.vdot(data, probe), np.vdot(x, op.adjoint(probe)), atol=1e-9
    )


def evaluate_case(seed: int):
    """Measure both methods on a single mask and save their shared comparison."""
    rows, curves = [], []
    start = perf_counter()
    x = phantom(seed)
    m = mask(42 + seed)
    generated = perf_counter()
    op = Encoding(coils(64), m)
    prepared = perf_counter()
    full = fft2c(op.maps * x)
    reference = np.linalg.norm(ifft2c(full), axis=0)
    assert nrmse(reference, abs(x)) < 1e-6
    data = m * full
    check_adjoint(op, x, data, seed)

    before = perf_counter()
    rss = np.linalg.norm(ifft2c(data), axis=0)
    middle = perf_counter()
    solution, history = cg(op.normal, op.adjoint(data))
    end = perf_counter()
    curves.extend(
        dict(seed=seed, step=i, normal_residual=r) for i, r in enumerate(history)
    )
    panels = [("Reference", reference), ("Mask", m)]
    for name, image, elapsed in [
        ("RSS", rss, middle - before),
        ("CG", abs(solution), end - middle),
    ]:
        rows.append(
            dict(
                seed=seed,
                method=name,
                fraction=m.mean(),
                nrmse=nrmse(image, reference),
                block_ssim=ssim(image, reference),
                recon_ms=elapsed * 1000,
                input_ms=(generated - start) * 1000,
                coils_ms=(prepared - generated) * 1000,
            )
        )
        panels.extend([(name, image), (name + " error x4", 4 * abs(image - reference))])
    save_start = perf_counter()
    save_panels(out / f"case{seed}.png", panels)
    save_ms = (perf_counter() - save_start) * 1000
    for row in rows:
        row["shared_png_ms"] = save_ms
    return rows, curves


def main() -> None:
    rows, curves, failures = [], [], []
    for seed in range(5):
        try:
            case_rows, case_curve = evaluate_case(seed)
            rows.extend(case_rows)
            curves.extend(case_curve)
        except Exception as error:
            failures.append({"seed": seed, "reason": repr(error)})

    report(
        failures=failures,
        regularization=0.001,
        max_steps=20,
        coils=8,
        mask_seed_offset=42,
    )
    if failures:
        raise RuntimeError(failures)
    table("cases", rows)
    table("residuals", curves)


if __name__ == "__main__":
    main()
