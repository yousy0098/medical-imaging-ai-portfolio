"""Check numerical results from the default runs without imposing timing thresholds."""

import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from experiment_utils import cg
from run import projects


def rows(key, file):
    with (projects[key] / "outputs" / file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summary(key, file="summary.json"):
    return json.loads((projects[key] / "outputs" / file).read_text(encoding="utf8"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without optimization flags")
    # Check repository documents without walking installed dependencies.
    docs = list(Path(".").glob("*.md"))
    for project in projects.values():
        docs.extend(project.rglob("*.md"))
    for doc in docs:
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8-sig")):
            assert (doc.parent / link).exists(), (doc, link)
    for path in Path(".").glob("P*/outputs/*.png"):
        with Image.open(path) as image:
            image.verify()
    matrix = np.array([[3, 1j], [-1j, 2]])
    rhs = np.array([1j, 2])
    solution, _ = cg(lambda x: matrix @ x, rhs)
    np.testing.assert_allclose(solution, np.linalg.solve(matrix, rhs), atol=1e-12)
    psf = rows("P01", "psf.csv")
    assert len(psf) == 384
    assert [
        int(r["offset"])
        for r in psf
        if r["mask"] == "uniform" and float(r["amplitude"]) > 0.99
    ] == [-64, -32, 0, 32]
    assert (
        summary("P02", "03_metrics.json")["test_R4"]["cnn_dc"][
            "mean_relative_data_residual"
        ]
        < 1e-5
    )
    assert summary("P03")["before"] > summary("P03")["after"]
    cases = rows("P04", "cases.csv")
    assert len(cases) == 10 and not summary("P04")["failures"]
    for rss, sense in zip(cases[::2], cases[1::2]):
        assert rss["seed"] == sense["seed"] and float(rss["nrmse"]) > float(
            sense["nrmse"]
        )
    assert summary("P05")["0.01"]["nrmse"] < summary("P05")["0.2"]["nrmse"]
    assert rows("P06", "inspection.csv")[3]["detected"] == "False"
    results = rows("P07", "ablation.csv")
    assert len(results) == 32
    for cnn, dc in zip(results[2::4], results[3::4]):
        assert float(dc["measurement"]) <= float(cnn["measurement"])
    assert summary("P08")["pixels"] == 38
    regression = rows("P09", "regression.csv")
    assert len(regression) == 8 * 289
    assert sum(r["status"] == "nonfinite_input" for r in regression) == 8
    assert max(float(r["delta"]) for r in regression if r["status"] == "ok") < 1e-9
    assert summary("P10")["error"] < 1e-8
    errors = [float(r["nrmse"]) for r in rows("P11", "angles.csv")]
    assert errors[0] > errors[1] > errors[2]
    segmentation = rows("P12", "cases.csv")
    test_ids = set(summary("P12")["splits"]["test"])
    assert len(segmentation) == 2 * len(test_ids) == 40
    for method in ("ce", "ce_dice"):
        cases = [r for r in segmentation if r["method"] == method]
        assert {int(r["case"]) for r in cases} == test_ids
        for case in cases:
            tp, fp, fn = (int(case[k]) for k in ("tp", "fp", "fn"))
            denom = 2 * tp + fp + fn
            expected = 2 * tp / denom if denom else 1.0
            assert np.isclose(float(case["dice"]), expected)
    print("PASS P01-P12, CG, Markdown links and PNG files")
