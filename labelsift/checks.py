"""The four checks. Each returns the photos it would remove and the reason why.

The numbers below were chosen on the practice collection only.
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

DARK, BRIGHT = 35, 225  # Average brightness, from 0 to 255
STATIC = 75  # More fine detail than any real photo had
BLURRED = 0.10  # Fine detail compared with overall contrast
GRID, SAME_PIXELS, SAME_CONTENT = 16, 0.95, 0.6
CROPS = (0, 1, 2, 3)  # Pixels cut from each edge
LABEL_GAP = 0.3
FOLDS = 5


def spoiled(photos: np.ndarray) -> dict[int, str]:
    """Too dark, too bright, static or blurred.

    A calm lake has less detail than a blurred city, so detail alone would
    throw away good lakes. Dividing by the photo's own contrast avoids that.
    """
    found = {}
    for i, photo in enumerate(photos):
        grey = photo.astype(np.float32).mean(2)
        middle = grey[1:-1, 1:-1]
        detail = np.abs(4 * middle - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]).mean()
        if grey.mean() < DARK:
            found[i] = "too dark"
        elif grey.mean() > BRIGHT:
            found[i] = "too bright"
        elif detail > STATIC:
            found[i] = "static"
        elif detail / (grey.std() + 0.5) < BLURRED:
            found[i] = "blurred"
    return found


def _thumbnails(photos, crop):
    """Tiny grey versions, adjusted so that brighter or darker copies still match."""
    x = torch.from_numpy(photos.astype(np.float32).mean(3))[:, None]
    x = x[:, :, crop:x.shape[2] - crop, crop:x.shape[3] - crop]
    x = torch.nn.functional.interpolate(x, (GRID, GRID), mode="bilinear", antialias=True).flatten(1).numpy()
    x -= x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def same(photos_a, content_a, photos_b, content_b) -> np.ndarray:
    """A yes/no table: is photo a the same picture as photo b, even if cropped or brightened?"""
    a, b = [_thumbnails(photos_a, c) for c in CROPS], [_thumbnails(photos_b, c) for c in CROPS]
    best = np.full((len(photos_a), len(photos_b)), -1, np.float32)
    for i in CROPS:
        np.maximum(best, a[0] @ b[i].T, out=best)
        np.maximum(best, a[i] @ b[0].T, out=best)
    return (best > SAME_PIXELS) & (content_a @ content_b.T > SAME_CONTENT)


def in_test_set(photos, content, test_photos, test_content) -> set[int]:
    return set(np.flatnonzero(same(photos, content, test_photos, test_content).any(1)).tolist())


def copies(photos, content) -> dict[int, int]:
    """Keeps the first of each matching group. Returns {copy: the photo that was kept}."""
    table, kept, found = same(photos, content, photos, content), [], {}
    for i in range(len(photos)):
        match = next((k for k in kept if table[i, k]), None)
        if match is None:
            kept.append(i)
        else:
            found[i] = match
    return found


def wrong_labels(content, labels) -> dict[int, tuple[str, float]]:
    """Asks a model that never saw the photo what it shows, and flags strong disagreement.

    Returns {photo: (suggested label, how strongly it disagrees, from 0 to 1)}.
    """
    names, y = np.unique(labels, return_inverse=True)
    if len(names) < 2 or np.bincount(y).min() < FOLDS:
        raise ValueError(f"Checking labels needs at least 2 classes with {FOLDS} photos each")
    chance = cross_val_predict(LogisticRegression(alpha=1.0, max_iter=2000), content, y, method="predict_proba",
                               cv=StratifiedKFold(FOLDS, shuffle=True, random_state=0))
    gap = chance.max(1) - chance[np.arange(len(y)), y]
    return {int(i): (str(names[chance[i].argmax()]), float(gap[i])) for i in np.flatnonzero(gap > LABEL_GAP)}
