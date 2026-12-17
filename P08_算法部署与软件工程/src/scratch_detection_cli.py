"""Run the P06 scratch detector on a grayscale file or a synthetic test line."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image


def main() -> None:
    # Support direct invocation from the project directory as well as run.py.
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from experiment_utils import out, report
    from scratch_detection import detect

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path)
    parser.add_argument("--threshold", type=float, default=0.65)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0, 1]")
    if args.image and args.image.resolve() in [
        (out / name).resolve() for name in ("mask.png", "summary.json")
    ]:
        parser.error("The input path conflicts with an output file")
    out.mkdir(exist_ok=True)
    start = perf_counter()
    if args.image:
        with Image.open(args.image) as im:
            data = np.asarray(im.convert("L")) / 255.0
    else:
        data = np.zeros((64, 64))
        data[24, 10:50] = 1
    # Time the kernel separately. Total time also includes loading, repetitions and PNG encoding.
    times = []
    for _ in range(100):
        before = perf_counter()
        result = detect(data, args.threshold)
        times.append((perf_counter() - before) * 1000)
    Image.fromarray(result).save(out / "mask.png")
    report(
        pixels=int(result.sum()),
        threshold=args.threshold,
        median_ms=np.median(times),
        p95_ms=np.percentile(times, 95),
        total_100_ms=(perf_counter() - start) * 1000,
    )


if __name__ == "__main__":
    main()
