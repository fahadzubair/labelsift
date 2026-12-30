# LabelSift

**Finds the bad photos in an AI training set, and measures what removing them is worth.**

[![Tests](https://github.com/fahadzubair/labelsift/actions/workflows/tests.yml/badge.svg)](https://github.com/fahadzubair/labelsift/actions/workflows/tests.yml)

![Examples of spoiled photos, copies and wrong labels that LabelSift found](docs/found.png)

## The problem

An AI model learns from examples, so it also learns from the bad ones. Large photo collections are full of them: wrong labels, blurred shots, the same picture saved twice.

The worst kind is hard to see. If a test photo is also in the training set, the model has already seen the answer, and its score looks better than it should.

Checking thousands of photos by hand is slow. Removing the wrong ones makes the model worse.

## The result

I took 5,000 clean satellite photos, planted 1,700 mistakes in them, and kept the answer key hidden until the cleaning was done.

| Planted mistake | Found |
|---|---|
| File that doesn't open | 50 of 50 |
| Photo that is also in the test set | 193 of 200 (97%) |
| Copy of another photo | 379 of 400 (95%) |
| Wrong label | 651 of 750 (87%) |
| Spoiled photo | 256 of 300 (85%) |
| **All mistakes** | **1,529 of 1,700 (90%)** |

It wrongly removed 80 of the 4,250 good photos (1.9%).

**Did it make a better model?** I trained the same model on four versions of the collection, 5 times each, and tested it on 3,000 clean photos.

| Trained on | Photos | Correct answers |
|---|---|---|
| The messy collection | 5,900 | 93.8% |
| Photos removed at random | 4,339 | 92.2% |
| **Cleaned by LabelSift** | **4,339** | **94.8%** |
| Every mistake removed, using the answer key | 4,250 | 95.6% |

Cleaning beat the messy collection in all 5 rounds, **with 26% fewer photos**. It gets about halfway from the messy result to the best possible one.

## How it works

```mermaid
flowchart LR
    A[Messy photos] --> B{Opens?}
    B --> C{Clear?}
    C --> D{Not in the<br/>test set?}
    D --> E{Not a copy?}
    E --> F{Label fits?}
    F --> G[Clean collection]
    G --> H[Train and measure]
    B & C & D & E & F -.->|No| R[Report with<br/>the reason]
```

Nothing is deleted. Each removal is written to a [report](results/final-report.csv) with its reason, so a person can disagree.

## The hard parts, and how I handled them

**A calm lake looks like a blurred photo.** Both have very little detail. A simple blur filter would have thrown away good lakes, and the model would have got worse at water. I compare detail with the photo's own contrast instead.

**Copies are rarely exact.** They get cropped, brightened or saved again. My first version found only about 60% of the copied test photos. Comparing slightly cropped versions raised that to 94% on the practice set.

**The labels can't be trusted to check themselves.** Each photo is judged by a model that was never shown that photo, so it can't just repeat a wrong label it memorised.

**Fewer photos could explain the result, not better photos.** So I also removed the same number at random. That made the model worse, which shows that what you remove is what matters.

**It is easy to fool yourself.** I chose every setting on a separate practice collection, saved them, and only then ran the final one. No photo appears in both.

I also broke 14 parts of the code on purpose to see if the tests would notice. They missed two, so I made those tests stronger.

## Try it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

**On your own photos**, sorted into one folder per label:

```bash
uv sync
uv run python -m labelsift.clean my-photos report.csv
```

**To repeat the experiment.** This downloads 95 MB of photos and took about 10 minutes on an Apple M3 Pro:

```bash
uv run python -m labelsift.experiment
```

Run the tests with `uv run pytest`.

## Tools, and why

| Tool | Used for |
|---|---|
| **PyTorch** | Fine-tuning a ResNet-18, and a ResNet-50 that describes what is in each photo |
| **scikit-learn** | Spotting labels that don't fit |
| **NumPy and Pillow** | Reading and comparing photos |
| **GitHub Actions** | Running the tests on every change |

## What it can't do yet

- I planted the mistakes myself, so real collections may be harder. The copy check in particular was built for small crops like the ones I planted.
- It was measured on one kind of photo. The settings should be checked again before using it on another.
- Roads (4.4%) and permanent crops (4.2%) lost more good photos than other classes. A person should look at those first.
- It compares every photo with every other one. That is fine for thousands, but millions would need a search index.

## Where it comes from

In the last quarter of 2025 I spent two months building an image data curation and fine-tuning pipeline for a client. The client is confidential. LabelSift is a new project from December 2026 on the same kind of problem. All the code is new, and no client data is used.

The photos are from [EuroSAT](https://zenodo.org/records/7711810) (MIT licence), by Helber, Bischke, Dengel and Borth.
