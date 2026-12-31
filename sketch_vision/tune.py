"""Fine-tunes a ResNet-50 to recognise sketches.

The model learned from a million photos, so it looks for fur, skin and shine. A
sketch has none of those. Fine-tuning teaches it to go by shape instead.

Taught with sketches alone, it forgets photos almost completely. So half of each
lesson is photos, and it learns the new thing without losing the old one.

Every run takes the same number of steps, whichever collection it learns from.
"""
import cv2
import numpy as np
import torch
from torchvision.models import resnet50

from .embed import device, to_tensor
from .fetch import need
from .sketches import SUBJECTS

SIZE = 224
STEPS, BATCH = 300, 32
PHOTOS = 0.5  # Share of each lesson that is ordinary photos, so the model doesn't forget them
RATE, NEW_RATE = 1e-4, 1e-3  # The last layer is new, so it learns faster than the rest


def photo_model():
    """The model as it comes, trained only on photos of 1,000 things."""
    model = resnet50()
    model.load_state_dict(torch.load(need("models/resnet/resnet50-11ad3fa6.pth"), weights_only=True))
    return model


def new_model():
    """The same model with 20 answers instead of 1,000. It starts from what it knew about our subjects."""
    model = photo_model()
    old = model.fc
    model.fc = torch.nn.Linear(old.in_features, len(SUBJECTS))
    with torch.no_grad():
        for i, (_, _, classes) in enumerate(SUBJECTS.values()):
            model.fc.weight[i] = old.weight[list(classes)].mean(0)
            model.fc.bias[i] = old.bias[list(classes)].mean()
    return model


def fit(picture) -> np.ndarray:
    return cv2.resize(picture, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def _vary(batch, pick):
    """Turns, moves and resizes each sketch a little, so the model can't memorise it."""
    n = len(batch)
    turn = torch.tensor(np.deg2rad(pick.uniform(-15, 15, n)), dtype=torch.float32)
    size = torch.tensor(pick.uniform(0.9, 1.5, n), dtype=torch.float32)
    flip = torch.tensor(pick.choice([-1, 1], n), dtype=torch.float32)
    move = torch.tensor(pick.uniform(-0.1, 0.1, (n, 2)), dtype=torch.float32)
    c, s = torch.cos(turn) * size, torch.sin(turn) * size
    how = torch.stack([torch.stack([c * flip, -s, move[:, 0]], 1), torch.stack([s * flip, c, move[:, 1]], 1)], 1)
    grid = torch.nn.functional.affine_grid(how, batch.shape, align_corners=False)
    return torch.nn.functional.grid_sample(batch, grid.to(batch.device), padding_mode="border", align_corners=False)


def _shares(y):
    """Each subject gets the same share of the lessons, however many pictures it has."""
    share = 1 / np.bincount(y)[y]
    return share / share.sum()


def fine_tune(lessons, seed, photos=None, steps=STEPS, model=None, last_only=False):
    """`lessons` is a list of sketch collections, each (pictures, y). They get equal time, whatever their size.

    `photos` is a collection of ordinary photos to keep in the lessons.

    `last_only` leaves everything but the last layer as it was, to see if that would have been enough.
    """
    torch.manual_seed(seed)
    pick = np.random.default_rng(seed)
    where = device()
    model = (model or new_model()).to(where).train()
    old = round(BATCH * PHOTOS) if photos else 0
    groups = [(some, np.asarray(y), (BATCH - old) // len(lessons)) for some, y in lessons]
    if photos:
        groups.append((photos[0], np.asarray(photos[1]), old))
    last = list(model.fc.parameters())
    body = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    learning = [{"params": body, "lr": RATE}, {"params": last, "lr": NEW_RATE}]
    if last_only:
        model.eval().requires_grad_(False)
        model.fc.requires_grad_(True)
    best = torch.optim.AdamW(learning, weight_decay=0.05)
    pace = torch.optim.lr_scheduler.OneCycleLR(best, [group["lr"] for group in learning], total_steps=steps)
    for _ in range(steps):
        rows = [pick.choice(len(labels), n, p=_shares(labels)) for _, labels, n in groups]
        batch = np.concatenate([some[now] for (some, _, _), now in zip(groups, rows)])
        right = torch.as_tensor(np.concatenate([labels[now] for (_, labels, _), now in zip(groups, rows)]))
        batch = _vary(to_tensor(batch).to(where), pick)
        loss = torch.nn.functional.cross_entropy(model(batch), right.to(where), label_smoothing=0.1)
        best.zero_grad()
        loss.backward()
        best.step()
        pace.step()
    return model


@torch.inference_mode()
def answers(model, pictures, classes=None) -> np.ndarray:
    """The subject the model picks for each picture. `classes` is for the photo model, which has 1,000 answers."""
    model.eval()
    where = next(model.parameters()).device
    out = torch.cat([model(to_tensor(pictures[i:i + 64]).to(where)).cpu() for i in range(0, len(pictures), 64)])
    if classes:
        out = torch.stack([out[:, list(c)].max(1).values for c in classes], 1)
    return out.argmax(1).numpy()
