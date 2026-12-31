"""The two ready-made models that look at video frames: OWL v2 and CLIP.

OWL finds things from a description: ask for "a hand-drawn sketch" and it
returns boxes. CLIP scores how well a picture matches a sentence. Neither was
trained on our subjects, so a new subject needs only a new folder name.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # Set before the import below: never look online, not even for updates

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor, Owlv2ForObjectDetection, Owlv2Processor

from .embed import device
from .fetch import need

ASK = ["a hand-drawn sketch", "a sketch of an object", "a drawing of a {}"]
EACH = 2  # Boxes per question

SKETCH = ["a sketch of a {}", "a line drawing of a {}", "a simple hand-drawn {}"]
# CLIP reads. Shown the words "how to draw a crab" it sees a crab, so written words need their own descriptions.
NOT_SKETCH = ["a photo of a {}", 'the words "how to draw a {}"', 'the word "{}" written on a plain background']
CLUTTER = ["a blank sheet of paper", "an empty page", "plain background", "wood texture",
           'the words "thanks for watching"', 'the words "like and subscribe"']


class Vision:
    def __init__(self, subjects: list[str]):
        owl, clip = need("models/owl/model.safetensors").parent, need("models/clip/pytorch_model.bin").parent
        self.where = device()
        self.owl_reads = Owlv2Processor.from_pretrained(owl)
        self.owl = Owlv2ForObjectDetection.from_pretrained(owl).to(self.where).eval()
        self.clip_reads = CLIPProcessor.from_pretrained(clip)
        self.clip = CLIPModel.from_pretrained(clip).to(self.where).eval()
        self.subjects = subjects
        sketch = np.mean([self._words([s.format(name) for name in subjects]) for s in SKETCH], 0)
        self.sketch = sketch / np.linalg.norm(sketch, axis=1, keepdims=True)
        self.other = self._words([s.format(name) for s in NOT_SKETCH for name in subjects] + CLUTTER)

    @torch.inference_mode()
    def _words(self, sentences):
        x = self.clip.get_text_features(**self.clip_reads(text=sentences, return_tensors="pt", padding=True).to(self.where))
        return self._unit(x)

    @staticmethod
    def _unit(x):
        x = getattr(x, "pooler_output", x)
        return (x / x.norm(dim=-1, keepdim=True)).float().cpu().numpy()

    @torch.inference_mode()
    def find(self, frames: list, label: str):
        """OWL. Returns boxes in pixels (frame, box, [left, top, right, bottom]) and how sure it is of each."""
        height, width = frames[0].shape[:2]
        side = max(height, width)  # OWL v2 adds empty space to make the frame square, and measures boxes on that square
        ask = [q.format(label) for q in ASK]
        boxes, sure = [], []
        for i in range(0, len(frames), 4):
            some = frames[i:i + 4]
            out = self.owl(**self.owl_reads(text=[ask] * len(some), images=some, return_tensors="pt").to(self.where))
            top = out.logits.sigmoid().topk(EACH, dim=1)  # frame, rank, question
            rows = torch.arange(len(some), device=top.indices.device)[:, None, None]
            x, y, w, h = out.pred_boxes[rows, top.indices].flatten(1, 2).unbind(-1)
            box = torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], -1) * side
            boxes.append(box.float().cpu().numpy())
            sure.append(top.values.flatten(1).float().cpu().numpy())
        limit = [width, height, width, height]
        return np.concatenate(boxes).clip(0, limit), np.concatenate(sure)

    @torch.inference_mode()
    def look(self, crops: list) -> np.ndarray:
        """CLIP. Describes each crop as a list of numbers."""
        found = [self.clip.get_image_features(**self.clip_reads(images=crops[i:i + 96], return_tensors="pt").to(self.where))
                 for i in range(0, len(crops), 96)]
        return np.concatenate([self._unit(x) for x in found])

    def is_sketch(self, looks) -> np.ndarray:
        """How likely each crop is a drawing, rather than a photo, words or an empty page. From 0 to 1."""
        x = 100 * looks @ np.concatenate([self.sketch, self.other]).T
        x = np.exp(x - x.max(1, keepdims=True))
        return x[:, :len(self.subjects)].sum(1) / x.sum(1)

    def name(self, looks) -> np.ndarray:
        """How well several crops of the same drawing fit each subject. Adds up to 1."""
        x = 100 * looks.mean(0) @ self.sketch.T
        x = np.exp(x - x.max())
        return x / x.sum()
