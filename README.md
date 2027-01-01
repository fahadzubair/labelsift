# Fine-Tuning ResNet-50 on ImageNet-Sketch

**Can sketches found automatically in videos teach a model more than a ready-made dataset? An automated pipeline with OWL v2 and CLIP finds them, labels them, and beats the baseline.**

[![Tests](https://github.com/fahadzubair/sketch-vision-fine-tuning/actions/workflows/tests.yml/badge.svg)](https://github.com/fahadzubair/sketch-vision-fine-tuning/actions/workflows/tests.yml)

![Drawings found in videos, cleaned up, and new drawings named by the model before and after fine-tuning](docs/sketches.png)

## The project at a glance

- **The goal:** teach an image model to recognise sketches: a crab, a sailboat, an elephant.
- **The baseline:** ResNet-50, a well-known image model, fine-tuned on ImageNet-Sketch, a well-known sketch dataset. This is the score to beat.
- **The challenge:** find new sketches inside "how to draw" videos and label them, with nobody watching the videos.
- **The result:** on real hand drawings, the baseline gets **52%** right. With the sketches the pipeline found, the same model gets **85%**.
- **Where it runs:** anywhere, including closed environments with no internet.

*The first part of this page is for everyone. The [technical guide](#technical-guide) then explains every step in depth, starting from how a computer sees a picture.*

# The problem and the solution

## Why this matters

A model is only as good as the examples it learns from. Good examples are expensive, because people usually have to find and label them one by one.

Videos are full of free examples, but they are buried. In a drawing lesson there is a title, a photo of the real thing, an empty page, half-finished lines and a goodbye screen. Some videos are even about something else. Feed all that to a model and it learns the wrong things.

So the real product here is not the model. It is the **automated data pipeline**: videos go in, and clean, labelled sketches come out. The model is the proof. If it gets better with this data, the pipeline works.

## How it works

```mermaid
flowchart LR
    A["Drawing<br/>videos"] --> B["Pick a few<br/>frames"]
    B --> C["Find the<br/>sketch"]
    C --> D["Name<br/>it"]
    D --> E["Clean<br/>it up"]
    E --> F["Teach and test<br/>the model"]
    classDef start fill:#e2e8f0,stroke:#64748b,color:#0f172a
    class A start
    classDef work fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class B,C,D,E work
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class F good
```

1. **Pick a few frames.** Lessons end with the finished drawing, so only a few moments near the end are looked at. This makes it about 300 times cheaper.
2. **Find the sketch.** An AI model called OWL finds the drawing in the picture.
3. **Name it.** A second AI model, CLIP, checks that it really is a drawing and that it matches its label. If a "camera" video shows an umbrella, it is set aside.
4. **Clean it up.** Paper colour and shadows are removed, leaving black lines on white.
5. **Teach the model**, and test it on sketches it has never seen.

Every video gets a line in a [report](results/sketch-final-report.csv) that says what was kept, what wasn't, and why.

## The results

Every model answers the same question: which of 20 subjects is this?

| ResNet-50 taught with | Real hand drawings | ImageNet-Sketch | Ordinary photos |
|---|---|---|---|
| Nothing extra (the model as it comes) | 13% | 74% | 95% |
| **The baseline:** ImageNet-Sketch | 52% | 96% | 97% |
| ImageNet-Sketch + every bright video frame, the simple way | 60% | 94% | 97% |
| **ImageNet-Sketch + the sketches this pipeline found** | **85%** | 95% | 96% |

**The pipeline works.** It adds **33 points** on real hand drawings, and the price is about 1 point on the other two tests.

**Better data beats more data.** The simple way uses 5,031 video frames and adds 8 points. The pipeline picks 1,034 sketches and adds 33.

*These numbers come from 600 drawing lessons filmed with code for this project, so that every answer is known. [Here is why](#2-finding-the-videos).*

# Technical guide

You don't need a machine learning background for this part. Every term is explained the first time it is used.

| Step | What does the work | What goes in | What comes out |
|---|---|---|---|
| [1. The baseline](#1-the-baseline) | ResNet-50 | ImageNet-Sketch | The score to beat |
| [2. Finding the videos](#2-finding-the-videos) | A search over HowTo100M | 1,238,911 videos | 1,146 drawing lessons |
| [3. From video to frames](#3-from-video-to-frames) | OpenCV | 30 pictures a second | 1 picture in 300 |
| [4. Finding the sketch](#4-finding-the-sketch-owl-v2) | OWL v2, base, patch 16 | A frame | Boxes around possible sketches |
| [5. Checking and naming it](#5-checking-and-naming-it-clip) | CLIP ViT-B/32 | Each box | "A sketch of a crab", or thrown away |
| [6. Cleaning it up](#6-cleaning-it-up) | OpenCV | A photo of paper | Black lines on white |
| [7. The model](#7-the-model-resnet-50) and [8. fine-tuning](#8-the-fine-tuning) | ResNet-50 | Labelled sketches | A model that knows sketches |

### First, how does a computer see a picture?

To a computer, a picture is a grid of numbers. A small 224 × 224 colour picture is 224 × 224 dots with three numbers each, for red, green and blue: about 150,000 numbers.

A **vision model** turns those numbers into meaning. It does this with millions of adjustable numbers called **parameters**. Training means showing it examples and nudging the parameters until its answers are right. **Fine-tuning** means taking a model that somebody already trained on a huge collection, and training it a little more on your own.

Sketches are hard because most models learned from photos. In a photo, a crab is red, shiny and textured. In a sketch it is a few black lines. The colour and texture the model relies on are gone, and only the shape is left.

## 1. The baseline

A result means nothing without something to compare it with. So the first step was the obvious solution:

1. Take [ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch), about 50,000 sketches of the 1,000 subjects in ImageNet.
2. Fine-tune ResNet-50 on one part of it.
3. Test it on sketches from the other part, which it has never seen.

This repository uses 20 everyday subjects. That is 1,985 ImageNet-Sketch pictures: 1,214 to learn from, 187 to choose settings on, and 584 kept for the final test. Copies of the same sketch always stay in the same part. Otherwise the test would contain answers the model has already seen.

The baseline got **96%** right on the ImageNet-Sketch test. That is a strong score, and it hides a weakness: on ordinary hand drawings, the kind people really make, it got only **52%**.

**Why? The examples were too easy.** I sorted sketches into three levels by how sure CLIP, a separate model, is about what they show:

| | Easy | Medium | Difficult |
|---|---|---|---|
| ImageNet-Sketch, to learn from | 76% | 15% | 9% |
| **Sketches found in videos** | 54% | 23% | 23% |
| The hand drawings in the test | 58% | 22% | 20% |

ImageNet-Sketch is mostly clean, professional artwork. A model that only sees easy examples struggles when a rough one comes in. The new data had to include **easy, medium and difficult** sketches, and videos of people drawing have all three.

## 2. Finding the videos

[HowTo100M](https://www.di.ens.fr/willow/research/howto100m/) is a public research dataset of how-to videos from YouTube. Its name comes from its 136 million short clips. They are cut from 1.2 million videos.

Almost all of it is cooking, repairs and crafts. So the first filter is on the topic:

```mermaid
flowchart LR
    A["1,238,911 videos<br/>25,312 topics"] -->|"Topic starts with<br/>Draw or Sketch"| B["1,146 drawing lessons<br/>27 topics"]
    B --> C["A few frames<br/>from each"] --> D["Labelled<br/>sketches"]
    D ~~~ Z[" "]
    style Z fill:none,stroke:none
    classDef start fill:#e2e8f0,stroke:#64748b,color:#0f172a
    class A start
    classDef work fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class B,C work
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class D good
```

Among them are "Draw a Crab", "Draw a Panda" and "Draw a Bunny". [`find_lessons.py`](sketch_vision/find_lessons.py) repeats this search in seconds.

**The videos measured on this page are not from YouTube.** Those belong to the people who made them, and nobody has written down what each frame shows. So for this public project I filmed 600 lessons with code: real hand drawings, drawn line by line on a desk, with titles, photos, pencils and wrong labels. Because I made them, I know the right answer for every second, and the pipeline can be marked like an exam.

## 3. From video to frames

This was the biggest engineering problem, and it comes before any AI.

A video is 30 pictures, or **frames**, every second. A 10-minute lesson has 18,000 of them. If 1,146 lessons are 10 minutes each, that is over **20 million pictures**, and each one has to go through two large AI models.

**First approach: look at every frame.** It works, and it is hopeless. At the speed I measured, it would take about 98 days on this computer.

**Then I looked at how a lesson is built.** Two things stand out:

- **The finished drawing is at the end.** In a video on drawing a car, the first minutes show a title, an empty page and a few lines. The finished car comes near the end. So the first **70%** is skipped.
- **Neighbouring frames are almost the same.** Nothing important changes in a thirtieth of a second. So only **one frame every 3 seconds** is looked at, which is 1 in 90.

```mermaid
flowchart LR
    A["10-minute lesson<br/>18,000 frames"] -->|"Skip the first 70%"| B["Last 3 minutes<br/>5,400 frames"]
    B -->|"1 frame every 3 seconds"| C["60 frames<br/>for the AI models"]
    C ~~~ Z[" "]
    style Z fill:none,stroke:none
    classDef start fill:#e2e8f0,stroke:#64748b,color:#0f172a
    class A start
    classDef work fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class B work
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class C good
```

| | Frames from a 10-minute lesson | Time for 1,146 lessons |
|---|---|---|
| Every frame | 18,000 | about 98 days |
| Only the last 30% | 5,400 | about 29 days |
| **Last 30%, one frame every 3 seconds** | **60** | **about 8 hours** |

That is **300 times less work**. The program also jumps straight to each frame it needs, instead of playing the video to get there.

**Does it lose anything?** I ran both ways on the same 20 practice videos:

| | Time | Correct sketches |
|---|---|---|
| One frame every second, whole video | 326 seconds | 38 of 38 |
| **Last 30%, one frame every 3 seconds** | **38 seconds** | 36 of 38 |

Even against the lighter plan of one frame a second, it is 9 times faster, for almost the same sketches. In the final run, the AI models looked at 2,920 of 798,690 frames.

**Skipping created a new problem.** To tell a real drawing from a picture lying on the desk, the program has to see the page before it was drawn on. But that part is now skipped. So it also takes 6 quick peeks at the earlier part of the video. They are only compared dot by dot, which costs almost nothing. No AI model looks at them.

The code is in [`extract.py`](sketch_vision/extract.py): `pick_frames` chooses the frames and `read` fetches them.

## 4. Finding the sketch: OWL v2

**What it is.** OWL is an **object detector**: it looks at a picture and draws a box around each thing it finds. Older detectors only know a fixed list, such as "car, dog, chair", and adding "sketch" means collecting thousands of examples and training again. OWL is **open-vocabulary**: you describe what you want in plain English, and it looks for that. The name is short for *Vision Transformer for Open-World Localization*.

**The exact version:** [`google/owlv2-base-patch16-ensemble`](https://huggingface.co/google/owlv2-base-patch16-ensemble) by Google, with 155 million parameters.

**How it works inside:**

```mermaid
flowchart LR
    A["Frame, cut into<br/>3,600 patches"] --> C["Vision transformer<br/>12 layers"]
    F["'a hand-drawn<br/>sketch'"] --> G["Text transformer<br/>12 layers"]
    C -->|"A box for<br/>every patch"| J["Best boxes"]
    C -->|"Meaning of<br/>every patch"| I{"How well<br/>do they<br/>match?"}
    G -->|"Meaning of<br/>the words"| I
    I --> J
    J ~~~ Z[" "]
    style Z fill:none,stroke:none
    classDef start fill:#e2e8f0,stroke:#64748b,color:#0f172a
    class A,F start
    classDef work fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class C,G work
    classDef check fill:#fef3c7,stroke:#d97706,color:#0f172a
    class I check
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class J good
```

1. The frame is cut into 3,600 small squares, called **patches**.
2. A **transformer** lets every patch look at all the others. That is how a patch with one curved line learns that it is part of a crab.
3. Each patch suggests one box, and a list of 512 numbers describing what is inside. Such a list is called an **embedding**. Things with similar meanings get similar numbers.
4. The words go through a second transformer and become 512 numbers too.
5. Where the numbers of a patch and the words are close, OWL has found what you asked for.

**Why v2.** It looks closer: it cuts the frame into 3,600 patches, where the common small version of the first OWL uses 576. And it was trained by **self-training**: an earlier OWL labelled a huge collection of web pictures, and the new one learned from them. It is slower for each frame, and looking at 300 times fewer frames is what makes it affordable.

**How I use it.** For each frame I ask three questions and take the best two boxes for each, so 6 suggestions:

> "a hand-drawn sketch" · "a sketch of an object" · "a drawing of a crab"

I don't trust OWL's favourite. It often likes the photo beside the page, or the whole sheet of paper. OWL is good at **where**. For **what**, I ask CLIP.

## 5. Checking and naming it: CLIP

**What it is.** CLIP is a model that understands pictures and sentences together. OpenAI trained it on 400 million pictures with their captions, until each picture's numbers landed close to its own caption's and far from the others. So it can answer the question "how well does this sentence describe this picture?" for sentences nobody trained it on.

**The exact version:** [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32), also written **ViT-B/32**, with 151 million parameters.

| Part | Details |
|---|---|
| Picture side | 224 × 224 picture, 49 patches of 32 × 32, transformer with 12 layers, 768 numbers wide |
| Text side | Up to 77 word pieces, transformer with 12 layers, 512 numbers wide |
| Meeting point | Both end as 512 numbers. The closer they are, the better the match |

**How I use it.** CLIP has three jobs here.

**Job 1: is this a drawing at all?** Each box is compared with two groups of sentences:

| A drawing | Not a drawing |
|---|---|
| "a sketch of a crab" | "a photo of a crab" |
| "a line drawing of a crab" | "the words 'how to draw a crab'" |
| "a simple hand-drawn crab" | "a blank sheet of paper", "wood texture" |

The words matter, because **CLIP can read**. Shown a title card saying "how to draw a crab", it answered "crab". Giving it sentences about written words solved that.

**Job 2: which box is best?** Each box gets one score:

> how much CLIP thinks it is a drawing × how much of the box was drawn on × √(how sure OWL is)

The square root lets OWL have a say without overruling the others. The best box of the last two good frames is kept.

**Job 3: is the label right?** The label comes from the video's topic, and topics can be wrong. CLIP compares the sketch with every subject. If another subject fits much better than the label, the video is set aside.

**One more check needs no AI.** A finished picture lying on the desk can look just like the drawing. But a real drawing **grows**, and a picture on the desk never changes. So at least 2% of the box must have changed since the scene began. This also solved a habit of OWL v2, which likes to box the whole sheet of paper. That box is mostly empty, so it scores lower. On the practice videos, good crops went from 173 to 187 out of 200.

## 6. Cleaning it up

A frame is a photo of paper, with a colour, a shadow and a tilt. ImageNet-Sketch pictures are black lines on white. If the two look different, a model can learn the paper instead of the drawing.

So every crop goes through a small scanner: estimate the brightness of the paper around each dot, divide by it, and stretch the contrast. Then white space is added to make it square, because models trim pictures to a square, and that would cut off a crocodile's head and tail.

Padding and scanning raised CLIP's correct names from 67% to 86% on the practice videos of my first version.

## 7. The model: ResNet-50

**What it is.** ResNet-50 is a **convolutional network** with 50 layers. A convolution slides a small window over the picture and looks for one pattern, such as an edge. Early layers find edges and curves, middle layers combine them into parts such as a claw or a wheel, and the last layers recognise whole things.

**The exact version:** torchvision's `resnet50-11ad3fa6` (IMAGENET1K_V2), trained on 1.28 million ImageNet photos.

| Stage | What comes out | Blocks | Parameters | Roughly what it sees |
|---|---|---|---|---|
| Picture | 224 × 224 × 3 | | | Red, green, blue |
| First convolution | 112 × 112 × 64 | | 9,536 | Edges |
| Shrink (max pool) | 56 × 56 × 64 | | 0 | |
| Stage 1 | 56 × 56 × 256 | 3 | 215,808 | Corners, curves |
| Stage 2 | 28 × 28 × 512 | 4 | 1,219,584 | Textures, simple shapes |
| Stage 3 | 14 × 14 × 1,024 | 6 | 7,098,368 | Parts: claws, wheels, wings |
| Stage 4 | 7 × 7 × 2,048 | 3 | 14,964,736 | Whole objects |
| Average | 2,048 | | 0 | One summary of the picture |
| **Last layer** | **1,000 → 20 answers** | | **2,049,000 → 40,980** | **The answer** |

Going down, the picture gets smaller and the description gets richer: from 224 × 224 dots with 3 numbers each, to one list of 2,048 numbers for the whole picture.

**Each block has a shortcut**, and that is the idea that made ResNet famous:

```mermaid
flowchart LR
    A[In] --> B["1 × 1<br/>squeeze"] --> C["3 × 3<br/>look around"] --> D["1 × 1<br/>expand"] --> E((+)) --> F[Out]
    A -->|"shortcut"| E
    F ~~~ Z[" "]
    style Z fill:none,stroke:none
    classDef start fill:#e2e8f0,stroke:#64748b,color:#0f172a
    class A start
    classDef work fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class B,C,D work
    classDef check fill:#fef3c7,stroke:#d97706,color:#0f172a
    class E check
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class F good
```

A block doesn't replace what it was given. It adds a correction to it. Before this, very deep networks were hard to train, because the learning signal faded on its way back through the layers. The shortcut gives it a clear road. The 16 blocks have 3 layers each. With the first convolution and the last layer, that makes 50.

## 8. The fine-tuning

### What I changed

| | Before | After |
|---|---|---|
| Last layer | 1,000 answers | **20 answers** |
| How it starts | | **From what the model already knew** |
| Parameters | 25,557,032 | 23,549,012 |
| Which layers learn | | **All of them, at two speeds** |

**The new last layer doesn't start from zero.** Normally it gets random numbers and has to learn everything again. But ImageNet already has four kinds of crab, two kinds of crocodile and six kinds of butterfly. So "crab" starts as the average of the four crab answers. The model begins with an opinion, and training only has to correct it.

**The whole model learns, not just the end.** A cheaper way is to freeze everything and train only the last layer. I tried it: it stopped at 62% on hand drawings, against 85% when every layer learns. The earlier layers have to learn that lines matter more than texture.

### One training step

```mermaid
flowchart LR
    A["32 pictures"] --> B["Model<br/>guesses"] --> C["How wrong?<br/>(the loss)"] --> D["Which parameters<br/>caused it?"] --> E["Nudge<br/>them"]
    E -->|"Next 32 pictures, 300 times in all"| A
    E ~~~ Z[" "]
    style Z fill:none,stroke:none
    classDef start fill:#e2e8f0,stroke:#64748b,color:#0f172a
    class A start
    classDef work fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class B,D work
    classDef check fill:#fef3c7,stroke:#d97706,color:#0f172a
    class C check
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class E good
```

This is repeated 300 times. Every batch of 32 is mixed on purpose: **8 ImageNet-Sketch pictures, 8 video sketches and 16 photos**. The baseline gets 16 ImageNet-Sketch pictures and 16 photos.

| Setting | Value | Why |
|---|---|---|
| Learning rate, last layer | 0.001 | It is new, so it takes bigger steps |
| Learning rate, all others | 0.0001 | They know a lot already. Big steps would erase it |
| Schedule | One cycle | Starts gently, speeds up, then slows down to settle |
| Optimiser | AdamW, weight decay 0.05 | Sets the step for each parameter, and keeps them all small |
| Loss | Cross-entropy, label smoothing 0.1 | Punishes wrong answers, and too much confidence |
| Picking examples | Every subject equally often | 306 butterflies must not drown out 50 umbrellas |
| Variation | Turn ±15°, resize, shift, mirror | It never sees the same picture twice, so it can't memorise |

### Not forgetting the old skill

Taught with sketches alone, the model gets good at sketches, and its score on ordinary photos falls from 95% to **36%**. This is called **catastrophic forgetting**: new lessons overwrite old ones.

The cure is **rehearsal**. Half of every batch is ordinary photos, so the old skill is practised while the new one is learned. The score on photos stays at 96%, and the score on hand drawings is higher too.

## 9. Did it beat the baseline?

**First, how good is the data?** Out of 600 videos the pipeline kept 1,034 sketches. **93%** were a finished drawing with a good crop, and **91%** had the right label as well. It caught 49 of the 64 videos with a wrong label.

**Then, what did the model learn from it?**

| Taught with | Hand drawings | ImageNet-Sketch | Photos |
|---|---|---|---|
| Nothing extra | 13.3% | 73.6% | 95.3% |
| **Baseline:** ImageNet-Sketch | 51.7% | 95.6% | 97.5% |
| Video sketches only | 85.2% | 83.3% | 96.9% |
| Both, but no photos | 80.7% | 94.1% | 35.8% |
| Both, but only the last layer learns | 61.7% | 88.4% | 98.8% |
| ImageNet-Sketch + every bright frame | 59.7% | 94.4% | 97.5% |
| **ImageNet-Sketch + video sketches** | 84.8% | 94.7% | 96.4% |
| ImageNet-Sketch + perfect sketches, from the answer key | 86.9% | 94.1% | 97.0% |

Perfect sketches would add only 2.1 points more on hand drawings. So the pipeline already delivers nearly everything these videos have to give.

**Where did the gain come from?** From every level of difficulty:

| Hand drawings | Easy | Medium | Difficult |
|---|---|---|---|
| Baseline | 60% | 45% | 34% |
| **With video sketches** | **95%** | **82%** | **58%** |

The baseline learned to recognise clean artwork. The video sketches include rough ones, so the model learned what people really draw.

**What did it cost?** About 1 point on ImageNet-Sketch (95.6% to 94.7%) and 1 on photos. The baseline had nearly reached the top of its own test, so there was little left to win there. Half of its sketch time now goes to a different kind of drawing. Video sketches alone do just as well on hand drawings, but lose 12 points on ImageNet-Sketch. Together they make the best all-round model.

**One thing to keep in mind.** The drawings in the videos and the hand drawings in the test are different drawings, but they come from the same public collection. So part of the gain is a matching drawing style. ImageNet-Sketch, which comes from elsewhere, shows no gain.

### How I kept the test fair

- Every model gets the same 300 steps, so the only difference is the data.
- Each number is the average of three runs, because one run can be lucky.
- Settings were chosen on separate practice data. The final test was used at the end.
- The answer key is opened only after the extraction has finished.
- No drawing is used for both teaching and testing.

There are 60 automated tests. I also broke the new code on purpose in 26 places to check that the tests notice.

## 10. Running with no internet

Companies with sensitive data often work on computers that are not connected to the internet. There you can't install a library or download a model, and anything forgotten means another trip. So one command packs everything:

```bash
uv run python -m sketch_vision.bundle --for linux   # or linux-arm, mac
```

```mermaid
flowchart LR
    subgraph ON["With internet"]
        A["Models, libraries<br/>and code"] --> B["One folder<br/>1.6 GB"]
    end
    subgraph OFF["No internet"]
        C{"Every file<br/>unchanged?"} -->|Yes| D["Install"] --> E["Run"]
        C -->|No| X["Stop"]
    end
    B -->|"Carried<br/>across"| C
    style ON fill:none,stroke:#64748b
    style OFF fill:none,stroke:#64748b,stroke-dasharray:5
    E ~~~ Z[" "]
    style Z fill:none,stroke:none
    classDef start fill:#e2e8f0,stroke:#64748b,color:#0f172a
    class A start
    classDef work fill:#dbeafe,stroke:#2563eb,color:#0f172a
    class B,D work
    classDef check fill:#fef3c7,stroke:#d97706,color:#0f172a
    class C,X check
    classDef good fill:#dcfce7,stroke:#16a34a,color:#0f172a
    class E good
```

On the other side, `sh install.sh` checks the fingerprint of every file, then installs only from the folder. A missing, changed or extra file stops it.

This is proven, not promised. On every change, GitHub packs the folder, switches the network off, installs it, and runs the real models on [sample videos](samples).

## 11. Cleaning a photo collection too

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
| **Transformers** | OWL v2 and CLIP, loaded from disk |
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

**To list the drawing lessons in HowTo100M:**

```bash
uv run python -m sketch_vision.fetch data/sources/howto100m
uv run python -m sketch_vision.find_lessons lessons.csv
```

**To clean a photo collection**, sorted into one folder per label:

```bash
uv run python -m sketch_vision.clean my-photos report.csv
```

**To repeat the experiments.** These took about 75 and 10 minutes on an Apple M3 Pro:

```bash
uv run python -m sketch_vision.fetch
uv run python -m sketch_vision.sketch_experiment
uv run python -m sketch_vision.experiment
```

Run the tests with `uv run pytest`.

</details>

## What it can't do yet

- The lessons are made-up videos of real hand drawings, so that every answer is known. Real footage has moving cameras and hands in the way, and the settings should be checked again on it.
- It expects the drawing to be finished in the last part of the video. A lesson that ends with a long talk would be missed.
- It keeps a wrong label now and then: 15 of the 64 misfiled videos got through, and 33 good videos were set aside by mistake.
- The test drawings come from the same collection as the filmed ones. A test on drawings from somewhere else could show a smaller gain.
- It was measured on 20 subjects. Lobsters are still hard (38% right), and so are sea turtles (57%).

## Where it comes from

In the last quarter of 2025 I spent two months building a data curation and fine-tuning pipeline for a client. The task was the one on this page: fine-tune ResNet-50 on ImageNet-Sketch as a baseline, pull labelled sketches out of more than 1,000 drawing videos with OWL v2 and CLIP, and beat the baseline with them. Every tool was packaged to run inside the client's environment, which had no internet access.

The client is confidential. This is a new project from December 2026 on the same kind of problem. All the code is new, and no client data is used.

**Data:** drawings from [TU-Berlin sketches](https://huggingface.co/datasets/kmewhort/tu-berlin-svgs) by Eitz, Hays and Alexa (CC BY 4.0), photos from [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) by Li, Andreeto, Ranzato and Perona (CC BY 4.0) and [EuroSAT](https://zenodo.org/records/7711810) by Helber, Bischke, Dengel and Borth (MIT). The baseline uses [ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch) by Wang, Ge, Lipton and Xing. The list of how-to videos is [HowTo100M](https://www.di.ens.fr/willow/research/howto100m/) by Miech, Zhukov, Alayrac, Tapaswi, Laptev and Sivic, read from [this copy](https://huggingface.co/datasets/TornadoLabs/howto100m). **Models:** [OWL v2](https://huggingface.co/google/owlv2-base-patch16-ensemble), [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) and [ResNet](https://pytorch.org/vision/stable/models.html).

