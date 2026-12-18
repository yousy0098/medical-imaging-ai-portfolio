"""Compare two losses under identical training and held-out evaluation conditions."""

import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from synthetic_brain_mri import make_case, plan_training, sample_batch
from tumor_unet import TinyUNet, predict, segmentation_loss

OUT = Path(__file__).resolve().parents[1] / "outputs"
SPLITS = {
    "train": list(range(50)),
    "validation": list(range(100, 110)),
    "test": list(range(200, 220)),
}


def metrics(pred, truth):
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    denom = 2 * tp + fp + fn
    return {"dice": 2 * tp / denom if denom else 1.0, "tp": tp, "fp": fp, "fn": fn}


def fit(training, validation, plan, use_dice):
    # Reset both streams so the only experimental change is the loss function.
    torch.manual_seed(12)
    rng = np.random.default_rng(12)
    model = TinyUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    best_score = -1
    history = []
    for step in range(1, 151):
        model.train()
        x, y = sample_batch(training, plan, rng)
        loss = segmentation_loss(model(x), y, use_dice)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 30:
            continue
        model.eval()
        scores = [
            metrics(predict(model, image, plan["patch"]) >= 0.5, mask)["dice"]
            for image, mask, _ in validation
        ]
        score = float(np.mean(scores))
        history.append({"step": step, "validation_dice": score})
        if score > best_score:
            best_score, best_step = score, step
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval(), best_step, history


def summarize(rows):
    positive = [r for r in rows if r["kind"] != "negative"]
    negative = [r for r in rows if r["kind"] == "negative"]
    return {
        "positive_dice": float(np.mean([r["dice"] for r in positive])),
        "missed": sum(r["tp"] == 0 for r in positive),
        "negative_fp_cases": sum(r["fp"] > 0 for r in negative),
        "by_kind": {
            kind: float(np.mean([r["dice"] for r in positive if r["kind"] == kind]))
            for kind in ("typical", "small", "faint")
        },
    }


def comparison(test, predictions):
    """Display one prespecified case per group, including a negative control."""
    canvas = Image.new("RGB", (930, 744), "#111827")
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(["T1ce-like", "FLAIR-like", "Target", "CE", "CE + Dice"]):
        draw.text((116 + j * 164, 14), title, fill="white", font_size=16)
    for i, key in enumerate([202, 201, 204, 200]):
        image, truth, kind = test[key]
        y = 48 + i * 172
        draw.text((10, y + 55), f"#{key}\n{kind}", fill="white", font_size=16)
        for j, channel in enumerate(image):
            gray = np.where(
                channel.numpy() == 0, 0, np.clip(92 + channel.numpy() * 38, 0, 255)
            )
            tile = np.repeat(gray[:, :, None], 3, axis=2).astype(np.uint8)
            canvas.paste(Image.fromarray(tile).resize((160, 160)), (110 + j * 164, y))
        for j, mask in enumerate(
            [truth, predictions["ce"][key], predictions["ce_dice"][key]]
        ):
            overlay = tile.copy()
            overlay[mask.numpy()] = [49, 215, 160] if j == 0 else [255, 162, 65]
            canvas.paste(
                Image.fromarray(overlay).resize((160, 160), Image.Resampling.NEAREST),
                (110 + (j + 2) * 164, y),
            )
    canvas.save(OUT / "comparison.png")


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    training = [make_case(i) for i in SPLITS["train"]]
    validation = [make_case(i) for i in SPLITS["validation"]]
    plan = plan_training(training)
    summary = {
        "splits": SPLITS,
        "plan": plan,
        "seed": 12,
        "threshold": 0.5,
        "methods": {},
    }
    predictions, rows = {}, []
    test = {i: make_case(i) for i in SPLITS["test"]}
    for method in ("ce", "ce_dice"):
        model, step, history = fit(training, validation, plan, method == "ce_dice")
        predictions[method] = {}
        results = []
        for key, (image, truth, kind) in test.items():
            pred = predict(model, image, plan["patch"]) >= 0.5
            predictions[method][key] = pred
            results.append(
                dict(method=method, case=key, kind=kind, **metrics(pred, truth))
            )
        rows.extend(results)
        stats = summarize(results)
        print(method, stats, flush=True)
        summary["methods"][method] = dict(best_step=step, history=history, **stats)
    with (OUT / "cases.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
    )
    comparison(test, predictions)


if __name__ == "__main__":
    main()
