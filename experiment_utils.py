"""Save experiment results relative to the project directory selected by run.py."""

import csv
import json
from pathlib import Path

import numpy as np

out = Path("outputs")


def table(name, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report(**values):
    text = json.dumps(values, indent=2, allow_nan=False, default=lambda x: x.item())
    (out / "summary.json").write_text(text, encoding="utf8")
    print(text)


def cg(normal, rhs, steps=20, tol=1e-6):
    """Solve a Hermitian positive-definite system using a matrix-free operator."""
    x = np.zeros_like(rhs)
    residual = rhs.copy()
    direction = residual.copy()
    energy = np.vdot(residual, residual).real
    history = [float(np.sqrt(energy))]
    for _ in range(steps):
        if history[-1] <= tol * history[0]:
            break
        projected = normal(direction)
        # vdot conjugates its first argument. Positive definiteness implies positive curvature.
        curvature = np.vdot(direction, projected).real
        if not curvature > 0:
            raise ValueError("Check the adjoint and regularization term")
        alpha = energy / curvature
        x += alpha * direction
        residual -= alpha * projected
        new_energy = np.vdot(residual, residual).real
        direction = residual + (new_energy / energy) * direction
        energy = new_energy
        history.append(float(np.sqrt(energy)))
    return x, history
