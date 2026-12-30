# Fine-Tuning a Vision Model to Understand Sketches

**Computer vision that finds sketches in videos with OWL and CLIP, fine-tunes a model on them, and runs with no internet.**

[![Tests](https://github.com/fahadzubair/sketch-vision-fine-tuning/actions/workflows/tests.yml/badge.svg)](https://github.com/fahadzubair/sketch-vision-fine-tuning/actions/workflows/tests.yml)

![Drawings found in videos, cleaned up, and new drawings named by the model before and after fine-tuning](docs/sketches.png)

## In 30 seconds

- **The problem:** AI that is excellent with photos is nearly blind to simple hand drawings. Choosing between 20 everyday subjects, a well-known photo model got only **13%** right.
- **The product:** a pipeline that watches "how to draw" videos, finds the finished drawings, labels them, and teaches a model with them.
- **The result:** after fine-tuning, the same model got **84%** right on drawings it had never seen, and it is still just as good with photos.
- **Where it runs:** anywhere, including closed environments. All the AI models and tools travel in one folder, and nothing is downloaded or sent out.
- **How it's built:** Python and PyTorch, with OWL and CLIP for finding the drawings and ResNet-50 for recognising them.

*The first half of this page is for everyone. The second half is [for engineers](#for-engineers).*

# The business side

## Why this matters

A model is only as good as its examples. Good examples of sketches are rare, and labelling them by hand is slow and expensive.

Drawing lessons are full of them, but most of a lesson is not a drawing. There is a title, a photo of the real thing, an empty page, half-finished lines and a goodbye screen. Some videos are even filed under the wrong subject. Feed all that to a model and it learns the wrong things.

And the companies that need this most, the ones with sensitive data, often work on computers that are not connected to the internet.

## How it works

```mermaid
flowchart LR
    A[Drawing videos] --> B[Find the drawing]
    B --> C[Name it]
    C --> D[Clean it up]
    D --> E[Fine-tune]
    E --> F[Test on new sketches]
```

**1. Find the drawing.** An AI model called OWL is asked, in plain words, to find "a hand-drawn sketch" in every second of video.

**2. Name it.** A second model, CLIP, checks that it really is a drawing and says what it shows. If a video in the "camera" folder shows an umbrella, it is set aside.

**3. Clean it up.** Paper colour and shadows are removed, leaving black lines on white.

**4. Fine-tune.** A model that already understands photos is trained further on the sketches, so it learns to go by shape. Photos stay in the lessons, so it doesn't forget them.

**5. Test honestly.** The model is tested on drawings it has never seen, on sketches collected by other researchers, and on ordinary photos.

Nothing is thrown away silently. Every video gets a line in a [report](results/sketch-final-report.csv) that says what was kept, what wasn't, and why.

## The results

**Finding sketches.** From 600 videos it kept 1,026 sketches. **93%** were right on every count: a finished drawing, well cropped, with the right label. It caught 53 of the 64 misfiled videos.

**Teaching the model.** How many sketches did it name correctly, out of 20 subjects?

| Taught with | New hand drawings | Internet sketches | Ordinary photos |
|---|---|---|---|
| Nothing yet (the photo model as it comes) | 13% | 71% | 95% |
| Every bright frame, the simple way | 45% | 81% | 98% |
| **The sketches this pipeline found** | **84%** | **84%** | **97%** |
| Perfect sketches, using the answer key | 86% | 85% | 97% |

The sketches it found taught the model almost as much as perfect ones would. The simple way used nearly five times as many pictures and learned far less, so **better data beat more data**.

# For engineers

## The models

| Model | Its job here |
|---|---|
| **OWL-ViT** | Open-vocabulary detection: finds things from a description, so a new subject needs no new training |
| **CLIP** | Tells drawings from photos, words and empty paper, then names the drawing |
| **ResNet-50** | Fine-tuned to recognise the sketches |

Fine-tuning starts from the photo model's own knowledge: the new 20-answer layer is built from the matching ImageNet classes. The last layer learns ten times faster than the rest, and sketches are turned, moved and resized so they can't be memorised.

## The hard parts, and how I handled them

**The photo next to the page can look just like a drawing.** Sometimes it is one, and no image model could tell them apart. The video can: a real drawing grows while you watch, and a picture on the desk never changes. On the practice videos, that raised the share of correct boxes from 81% to 92%.

**CLIP cut off heads and tails.** It trims every picture to a square, which is bad news for a crocodile. Padding first, then removing the paper colour, raised correct names from 67% to 86%.

**CLIP can read.** Shown a title saying "how to draw a crab", it saw a crab. It now gets descriptions for written words too, so title cards are turned down.

**The model learned sketches by forgetting photos.** My first version got 82% on hand drawings, but only 11% on ordinary photos, down from 95%. A single test score would have hidden that. Now half of every lesson is photos, and it is good at both.

**A better score has to come from better data.** So every model gets the same number of training steps, and the results are averaged over three runs. I also compared with the simple way (keep every bright frame, because paper is white) and with perfect extraction.

**It is easy to fool yourself.** Settings were chosen on separate practice videos, then frozen. The answer key is opened only after the extraction is done, and no drawing is used for both teaching and testing.

There are 49 automated tests. I also broke the new code on purpose in 26 places to see if the tests would notice. They missed one, so I made that test stronger.

## Running with no internet

In a closed environment you can't install a library or download a model, and anything forgotten means another trip. So one command packs everything:

```bash
uv run python -m sketch_vision.bundle --for linux   # or linux-arm, mac
```

```mermaid
flowchart LR
    A[Models] --> D[One folder, 1.6 GB]
    B[Libraries] --> D
    C[Code] --> D
    D -->|Carried across| E[Check every file]
    E --> F[Install]
    F --> G[Run]
```

On the other side, `sh install.sh` checks the fingerprint of every file, then installs only from the folder. A missing, changed or extra file stops it.

This is proven, not promised. On every change, GitHub packs the folder, switches the network off, installs it, and runs the real models on [sample videos](samples).

## Cleaning a photo collection too

The project also checks collections you already have, for spoiled photos, copies, wrong labels, and photos that leaked from the test set.

I planted 1,700 mistakes in a collection of satellite photos and kept the answer key hidden. It found **90%** of them and wrongly removed 1.9% of the good photos. A model trained on the cleaned collection got 94.8% right, up from 93.8%, with 26% fewer photos.

<details>
<summary>Show the details</summary>

![Examples of spoiled photos, copies and wrong labels that were found](docs/found.png)

| Planted mistake | Found |
|---|---|
| File that doesn't open | 50 of 50 |
| Photo that is also in the test set | 193 of 200 (97%) |
| Copy of another photo | 379 of 400 (95%) |
| Wrong label | 651 of 750 (87%) |
| Spoiled photo | 256 of 300 (85%) |

| Trained on | Photos | Correct answers |
|---|---|---|
| The messy collection | 5,900 | 93.8% |
| Photos removed at random | 4,339 | 92.2% |
| **Cleaned by this project** | **4,339** | **94.8%** |
| Every mistake removed, using the answer key | 4,250 | 95.6% |

- **A calm lake looks like a blurred photo.** Comparing detail with the photo's own contrast keeps the lakes.
- **Copies are rarely exact.** Comparing slightly cropped versions raised the share of copied test photos found from about 60% to 93% on the practice set.
- **Labels can't check themselves.** Each photo is judged by a model that was never shown it.

</details>

## Tools, and why

| Tool | Used for |
|---|---|
| **PyTorch** | Fine-tuning, and running every model |
| **Transformers** | OWL and CLIP, loaded from disk |
| **OpenCV** | Reading videos, and cleaning up the drawings |
| **scikit-learn** | Spotting labels that don't fit |
| **uv and Docker** | Packing exact versions, and proving it works with no network |
| **GitHub Actions** | Running the tests on every change |

## Try it

<details>
<summary>Show the steps</summary>

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and about 2 GB for the models and libraries.

```bash
uv sync
uv run python -m sketch_vision.fetch models
uv run python -m sketch_vision.extract samples my-sketches
```

It looks at four sample videos and keeps drawings from three. The fourth is filed under the wrong subject. For your own videos, use one folder per subject, such as `my-videos/crab/lesson.mp4`.

**To clean a photo collection**, sorted into one folder per label:

```bash
uv run python -m sketch_vision.clean my-photos report.csv
```

**To repeat the experiments.** These took about 65 and 10 minutes on an Apple M3 Pro:

```bash
uv run python -m sketch_vision.fetch
uv run python -m sketch_vision.sketch_experiment
uv run python -m sketch_vision.experiment
```

Run the tests with `uv run pytest`.

</details>

## What it can't do yet

- The lessons are made-up videos of real hand drawings, so that every answer is known. Real footage has moving cameras and hands in the way, and the settings should be checked again on it.
- It expects the drawing to be finished near the end of its scene.
- It keeps a wrong label now and then: 11 of the 64 misfiled videos got through, and 34 good videos were set aside by mistake.
- It was measured on 20 subjects. Lobsters are still hard (29% right), and so are sea turtles (51%).

## Where it comes from

In the last quarter of 2025 I spent two months building an image data curation and fine-tuning pipeline for a client. We fine-tuned a vision model on sketches, used OWL and CLIP to pull the sketches out, and packaged every tool to run inside the client's environment, which had no internet access.

The client is confidential. This is a new project from December 2026 on the same kind of problem. All the code is new, and no client data is used.

**Data:** drawings from [TU-Berlin sketches](https://huggingface.co/datasets/kmewhort/tu-berlin-svgs) by Eitz, Hays and Alexa (CC BY 4.0), photos from [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) by Li, Andreeto, Ranzato and Perona (CC BY 4.0) and [EuroSAT](https://zenodo.org/records/7711810) by Helber, Bischke, Dengel and Borth (MIT). The second test uses [ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch) by Wang, Ge, Lipton and Xing. **Models:** [OWL-ViT](https://huggingface.co/google/owlvit-base-patch32), [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) and [ResNet](https://pytorch.org/vision/stable/models.html).
