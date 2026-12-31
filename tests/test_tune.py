import cv2
import numpy as np
import torch

from sketch_vision import sketch_experiment, tune


def tiny():
    model = torch.nn.Sequential()
    model.add_module("body", torch.nn.Sequential(torch.nn.Conv2d(3, 8, 5, 4), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(4), torch.nn.Flatten()))
    model.add_module("fc", torch.nn.Linear(128, 2))
    return model


def shapes(n, seed):
    """Wide lines or tall lines."""
    r, pictures = np.random.default_rng(seed), np.full((n, 64, 64, 3), 255, np.uint8)
    for i, at in enumerate(r.integers(16, 48, n)):
        if i % 2:
            pictures[i, at - 2:at + 2, 12:52] = 0
        else:
            pictures[i, 12:52, at - 2:at + 2] = 0
    return pictures, np.arange(n) % 2


def test_fine_tuning_learns_shapes_it_has_not_seen():
    torch.manual_seed(0)
    model = tune.fine_tune(*shapes(40, 0), seed=0, steps=120, model=tiny())
    pictures, y = shapes(40, 1)
    assert (tune.answers(model, pictures) == y).mean() > 0.9


def test_half_of_every_lesson_is_photos():
    """Sketches are all white here and photos all black, so we can count what the model is shown."""
    white, black = np.full((9, 64, 64, 3), 255, np.uint8), np.zeros((5, 64, 64, 3), np.uint8)
    for photos, expected in ((None, 0), ((black, [0, 1, 0, 1, 1]), tune.BATCH // 2)):
        model, dark = tiny(), []
        model.register_forward_pre_hook(lambda _, x: dark.append(int((x[0].mean((1, 2, 3)) < 0).sum())))
        tune.fine_tune(white, np.arange(9) % 2, seed=0, photos=photos, steps=3, model=model)
        assert dark == [expected] * 3


def test_last_layer_only_leaves_the_rest_as_it_was():
    for last_only in (True, False):
        model = tiny()
        body, last = model.body[0].weight.detach().clone(), model.fc.weight.detach().clone()
        tune.fine_tune(*shapes(8, 0), seed=0, steps=3, model=model, last_only=last_only)
        assert torch.equal(model.body[0].weight.cpu(), body) == last_only
        assert not torch.equal(model.fc.weight.cpu(), last)


def test_rare_subjects_get_the_same_share():
    share = tune._shares(np.array([0, 0, 0, 1]))
    assert np.allclose(share, [1 / 6, 1 / 6, 1 / 6, 1 / 2])


def test_varying_a_sketch_moves_it_but_keeps_it():
    pictures, _ = shapes(8, 2)
    batch = tune.to_tensor(pictures)
    varied = tune._vary(batch, np.random.default_rng(0))
    assert varied.shape == batch.shape and not torch.allclose(varied, batch)
    ink = [(v < 0).float().mean((1, 2, 3)) for v in (batch, varied)]
    assert (ink[1] > ink[0] * 0.3).all()


def test_the_photo_model_answers_with_our_subjects():
    class Photo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return torch.tensor([[9.0, 0, 5, 1], [0, 0, 1, 5]])  # The first answer isn't one of our subjects

    assert tune.answers(Photo(), np.zeros((2, 8, 8, 3), np.uint8), [(1, 2), (3,)]).tolist() == [0, 1]


def test_the_score_needs_the_right_moment_place_and_subject():
    box = {"left": 10, "top": 10, "right": 50, "bottom": 50}
    key = {"videos": [{"file": f, "label": "a", "truth": t} for f, t in (("1", "a"), ("2", "b"), ("3", "b"), ("4", "a"))],
           "frames": [{"file": f, "second": s, "done": d, "box": [10, 10, 50, 50]} for f in "1234" for s, d in ((0, 0.5), (1, 1.0))]}
    report = [{"video": "1", "second": 1.97, "result": "kept", **box}, {"video": "1", "second": 0, "result": "kept", **box},
              {"video": "1", "second": 1, "result": "kept", **box | {"left": 45, "right": 90}},
              {"video": "2", "second": 1, "result": "kept", **box}, {"video": "3", "second": 1, "result": "wrong subject", **box},
              {"video": "4", "second": 1, "result": "wrong subject", **box}]
    found = sketch_experiment.score(key, report)
    assert (found["kept"], found["kept_good_crop"], found["kept_good_crop_and_right_subject"]) == (4, 2, 1)
    assert (found["wrong_subject_videos"], found["wrong_subject_videos_caught"], found["right_videos_lost_as_wrong"]) == (2, 1, 1)


def test_filmed_drawings_are_never_test_drawings():
    used = [set(g) for g in (*sketch_experiment.FILM.values(), *sketch_experiment.TEST.values())]
    assert sum(map(len, used)) == len(set.union(*used)) == 80


def test_the_models_look_at_a_small_part_of_the_video(tmp_path):
    path = tmp_path / "videos" / "crab" / "a.mp4"
    path.parent.mkdir(parents=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(1200):
        out.write(np.zeros((48, 64, 3), np.uint8))
    out.release()
    assert sketch_experiment.frames_looked_at(tmp_path) == {"frames_in_the_videos": 1200, "frames_looked_at": 4}
    assert sketch_experiment.frames_looked_at(tmp_path, skip=0, every=1)["frames_looked_at"] == 40
