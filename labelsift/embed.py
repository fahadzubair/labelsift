"""Turns each photo into a list of numbers that describes what is in it.

Uses a ResNet-50 already trained on everyday photos. Photos that look alike get
numbers that are close together, which is what the checks rely on.
"""
import numpy as np
import torch
from torchvision.models import resnet50

from .fetch import need

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def to_tensor(photos, size=None):
    x = torch.stack([torch.from_numpy(np.asarray(p, dtype=np.uint8).copy()) for p in photos]).permute(0, 3, 1, 2).float() / 255
    if size:
        x = torch.nn.functional.interpolate(x, (size, size), mode="bilinear", antialias=True)
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


@torch.inference_mode()
def embed(photos, batch=128):
    model = resnet50()
    model.load_state_dict(torch.load(need("models/resnet/resnet50-11ad3fa6.pth"), weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval().to(device())
    out = [model(to_tensor(photos[i:i + batch], 128).to(device())).cpu() for i in range(0, len(photos), batch)]
    x = torch.cat(out).numpy()
    return x / np.linalg.norm(x, axis=1, keepdims=True)
