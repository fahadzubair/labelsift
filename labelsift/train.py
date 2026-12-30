"""Fine-tunes a ResNet-18 and measures it on test photos.

Every run takes the same number of steps. Otherwise a bigger collection would
also mean more training, and we couldn't tell which of the two made a difference.
"""
import numpy as np
import torch
from torchvision.models import resnet18

from .embed import device, to_tensor
from .fetch import need

STEPS, BATCH, RATE = 600, 64, 3e-4


def new_model(classes):
    model = resnet18()
    model.load_state_dict(torch.load(need("models/resnet/resnet18-f37072fd.pth"), weights_only=True))
    model.fc = torch.nn.Linear(model.fc.in_features, classes)
    return model


def fine_tune(photos, y, classes, seed, steps=STEPS, model=None):
    torch.manual_seed(seed)
    pick = np.random.default_rng(seed)
    where = device()
    model = (model or new_model(classes)).to(where).train()
    x, y = to_tensor(photos), torch.as_tensor(y)
    best = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    pace = torch.optim.lr_scheduler.OneCycleLR(best, RATE, total_steps=steps)
    order = np.empty(0, int)
    for _ in range(steps):
        while len(order) < BATCH:
            order = np.concatenate([order, pick.permutation(len(x))])
        now, order = order[:BATCH], order[BATCH:]
        batch = x[now]
        if pick.random() < 0.5:
            batch = batch.flip(3)
        if pick.random() < 0.5:
            batch = batch.flip(2)
        loss = torch.nn.functional.cross_entropy(model(batch.to(where)), y[now].to(where))
        best.zero_grad()
        loss.backward()
        best.step()
        pace.step()
    return model


@torch.inference_mode()
def accuracy(model, photos, y) -> float:
    model.eval()
    where = next(model.parameters()).device
    x = to_tensor(photos)
    guess = torch.cat([model(x[i:i + 256].to(where)).argmax(1).cpu() for i in range(0, len(x), 256)])
    return float((guess.numpy() == np.asarray(y)).mean())
