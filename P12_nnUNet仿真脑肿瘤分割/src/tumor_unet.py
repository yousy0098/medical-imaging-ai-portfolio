"""Small two-level U-Net and overlapping inference for binary segmentation."""

import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.InstanceNorm2d(outputs, affine=True),
        nn.LeakyReLU(0.01),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.InstanceNorm2d(outputs, affine=True),
        nn.LeakyReLU(0.01),
    )


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = block(2, 8)
        self.bridge = block(8, 16)
        self.decoder = block(24, 8)
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, image):
        skip = self.encoder(image)
        context = self.bridge(F.max_pool2d(skip, 2))
        # Match the spatial size explicitly before concatenating feature channels.
        up = F.interpolate(
            context, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.head(self.decoder(torch.cat([skip, up], dim=1)))


def segmentation_loss(logits, target, use_dice):
    ce = F.cross_entropy(logits, target)
    if not use_dice:
        return ce
    # Compute soft foreground Dice over the batch. Hard labels would block gradients.
    probability = logits.softmax(1)[:, 1]
    overlap = (probability * target).sum()
    dice = (2 * overlap + 1e-5) / (probability.sum() + target.sum() + 1e-5)
    return ce + (1 - dice)


def starts(length, patch):
    """Include the final window even when the stride does not divide the extent."""
    return sorted(set(range(0, length - patch + 1, patch // 2)) | {length - patch})


@torch.no_grad()
def predict(model, image, patch):
    height, width = image.shape[-2:]
    positions = [(y, x) for y in starts(height, patch) for x in starts(width, patch)]
    tiles = torch.stack([image[:, y : y + patch, x : x + patch] for y, x in positions])
    probabilities = model(tiles).softmax(1)[:, 1]
    # Downweight patch borders and divide by the accumulated weight at each pixel.
    axis = torch.linspace(-1, 1, patch)
    weight = torch.exp(-2 * (axis[:, None] ** 2 + axis[None, :] ** 2))
    scores = torch.zeros(height, width)
    weights = torch.zeros_like(scores)
    for (y, x), probability in zip(positions, probabilities):
        scores[y : y + patch, x : x + patch] += probability * weight
        weights[y : y + patch, x : x + patch] += weight
    return scores / weights
