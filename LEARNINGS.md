# What I learned: building an image classifier from scratch

This page explains what this project does and what I learned from it, in plain terms. For how to run it, see the [README](README.md).

**In one sentence:** I trained a deep neural network (ResNet-18, 11 million parameters) to recognise 10 kinds of objects in photos. I trained it from scratch on a laptop GPU in one hour and evaluated it honestly on images it had never seen.

**Skills used:** Python · PyTorch · convolutional neural networks · GPU training · experiment design (train / validation / test) · data augmentation · result reporting with matplotlib · conda environment setup.

---

## 1. The problem: image classification

The model gets a small colour photo (32×32 pixels) and must answer: *which of these 10 classes is it?*

`airplane` · `automobile` · `bird` · `cat` · `deer` · `dog` · `frog` · `horse` · `ship` · `truck`

The dataset is **CIFAR-10**: 60,000 labelled photos, a standard benchmark in machine learning. Random guessing scores 10%. This project aims for about 93–95%.

## 2. How the model learns (supervised learning)

Every training photo comes with its correct answer (its **label**). Nobody tells the model what a cat looks like. It learns by repeating one loop tens of thousands of times:

1. **Guess:** show the model a batch of 256 photos. It outputs a score for each of the 10 classes.
2. **Measure the error:** compare the guesses with the true labels. The size of the mistake is a single number, the **loss**.
3. **Adjust:** work out how much each of the 11 million weights contributed to the error (**backpropagation**). Then nudge every weight a little in the direction that reduces it (the **optimizer**).
4. **Repeat** with the next batch. One pass through all the training photos is one **epoch**.

The model gradually builds up its own features. Early layers detect edges and colours, middle layers detect textures and shapes like ears or wheels, and the last layer combines them into a decision. All of that comes from repeating this loop.

## 3. Why three separate sets of photos?

| Set | Size | Used for |
|---|---|---|
| **Training** | 45,000 | The photos the model learns from |
| **Validation** | 5,000 | Checked after every epoch to pick the best version of the model |
| **Test** | 10,000 | Used **once**, at the very end, to give the final score |

If you picked the best epoch by looking at the test set, you would be tuning the model to that set. The score would look better than the model really is. Keeping the test set untouched until the end makes the final number an honest estimate of performance on new photos.

---

## 4. Flowchart: how `train.py` works

```mermaid
flowchart TD
    A["Start: python train.py"] --> B["Read settings<br/>time budget, batch size, learning rate"]
    B --> C{"GPU available?"}
    C -- yes --> D["Use the RTX 4060"]
    C -- no --> D2["Fall back to CPU + warning"]
    D --> E
    D2 --> E
    E["Load CIFAR-10<br/>download once, normalise pixels"] --> F["Split: 45k train / 5k validation / 10k test<br/>move everything onto the GPU"]
    F --> G{"Resuming from<br/>a checkpoint?"}
    G -- yes --> H["Load model, optimizer and progress<br/>from last.pt"]
    G -- no --> I["Benchmark: time a few steps<br/>work out how many epochs fit in 60 min"]
    I --> J["Build ResNet-18, SGD optimizer,<br/>one-cycle learning-rate schedule"]
    H --> K
    J --> K

    subgraph EPOCH ["Repeat for each epoch"]
        K["Shuffle training photos"] --> L["Take a batch of 256"]
        L --> M["Augment: random crop + flip"]
        M --> N["Forward pass: model guesses classes"]
        N --> O["Loss: how wrong were the guesses?"]
        O --> P["Backward pass: compute gradients"]
        P --> Q["Optimizer updates the weights<br/>scheduler adjusts learning rate"]
        Q --> R{"More batches<br/>this epoch?"}
        R -- yes --> L
        R -- no --> S["Evaluate on validation set"]
        S --> T{"Best validation<br/>accuracy so far?"}
        T -- yes --> U["Save best.pt"]
        T -- no --> V
        U --> V["Log metrics.csv, save last.pt"]
    end

    V --> W{"More epochs?"}
    W -- yes --> K
    W -- no --> X["Load best.pt"]
    X --> Y["Final exam: evaluate ONCE on the test set"]
    Y --> Z["Save reports: training curves, confusion matrix,<br/>mistakes, summary.json, results.md"]
```

## 5. Which code does which step

Line numbers link to [train.py](train.py).

| Flowchart step | Code | What it does |
|---|---|---|
| Read settings | [`main()`, lines 254–267](train.py#L254-L267) | Command-line options such as `--minutes`, `--resume`, `--smoke` |
| GPU check | [lines 270–275](train.py#L270-L275) | Picks the GPU if available, otherwise the CPU with a warning |
| Load + normalise data | [`load_cifar10()`, lines 34–47](train.py#L34-L47) | Downloads CIFAR-10, turns photos into tensors, normalises the colours |
| Train / validation / test split | [lines 49–62](train.py#L49-L62) | Holds out 5,000 training photos for validation, with a fixed seed so it's repeatable |
| Augmentation | [`augment()`, lines 65–76](train.py#L65-L76) | Random 32×32 crop from a padded image + random left-right flip, done on the GPU |
| The model | [`BasicBlock` + `ResNet18`, lines 84–117](train.py#L84-L117) | 8 residual blocks, average pooling, then a final layer with 10 outputs |
| Optimizer + schedule | [`make_model_and_opt()`, lines 169–174](train.py#L169-L174) | SGD with momentum and weight decay; one-cycle learning rate |
| Benchmark epochs | [lines 297–313](train.py#L297-L313) | Times a few steps to fit the run into the time budget |
| Resume | [lines 283–292](train.py#L283-L292) | Continues an interrupted run from `last.pt` |
| Forward → loss → backward → update | [`train_steps()`, lines 130–152](train.py#L130-L152) | The core learning loop (lines 142–148 are the four steps) |
| Mixed precision | [`autocast_ctx()`, lines 123–127](train.py#L123-L127) | Runs the maths in bfloat16 on the GPU: about 2× faster |
| Evaluate | [`evaluate()`, lines 155–166](train.py#L155-L166) | Measures loss and accuracy without learning (`no_grad`) |
| Epoch loop, keep best, checkpoint | [lines 327–347](train.py#L327-L347) | Trains, validates, saves `best.pt`, `last.pt` and `metrics.csv` every epoch |
| Final test | [lines 353–355](train.py#L353-L355) | Loads the best model and tests it once |
| Reports | [`save_reports()`, lines 185–247](train.py#L185-L247) | Plots, confusion matrix, mistake gallery, `summary.json`, `results.md` |

### The core of learning, in 4 lines

Everything else in the script supports these lines in `train_steps()`:

```python
logits = model(xb)                                       # 1. guess
loss = F.cross_entropy(logits, yb, label_smoothing=0.1)  # 2. measure the error
loss.backward()                                          # 3. work out how each weight caused it
opt.step()                                               # 4. adjust the weights a little
```

---

## 6. Libraries used and why

| Library | Used for |
|---|---|
| **torch** (PyTorch) | The deep learning framework: tensors on the GPU, automatic gradients (`loss.backward()`), optimizers, saving checkpoints |
| `torch.nn` | Building blocks of the network: `Conv2d`, `BatchNorm2d`, `Linear`, `ReLU` |
| `torch.nn.functional` (`F`) | Functions without stored weights: `relu`, `cross_entropy` loss, `pad`, pooling |
| **torchvision** | Downloads and reads the CIFAR-10 dataset (`torchvision.datasets.CIFAR10`) |
| **numpy** | Builds the confusion matrix and prepares images for plotting |
| **matplotlib** | Draws the training curves, confusion matrix and mistake gallery as PNGs |
| `argparse` | Reads command-line options like `--minutes 30` |
| `json`, `csv` | Saves settings (`config.json`), results (`summary.json`) and per-epoch metrics (`metrics.csv`) |
| `os`, `time`, `datetime` | File paths, timing the run, naming each run folder by date |
| `math` | Imported but not currently used |

`argparse`, `json`, `csv`, `os`, `time`, `datetime` and `math` are built into Python, so nothing extra needs installing.

---

## 7. Key techniques and why they matter

| Technique | What it is | Why it helps |
|---|---|---|
| **Convolutional layers** | Small filters that slide across the image | Detect the same pattern (an edge, an eye) anywhere in the photo |
| **Residual connections** | Each block adds its input to its output: `out = F(x) + x` | Lets very deep networks train; the "ResNet" idea |
| **Batch normalisation** | Rescales activations inside the network | Makes training faster and more stable |
| **Data augmentation** | Random crops and flips of training photos | The model sees a slightly different version of each photo every time, so it can't simply memorise them and generalises better |
| **Label smoothing** | Targets of 90% sure instead of 100% sure | Discourages overconfidence |
| **Weight decay** | A small penalty on large weights | Reduces overfitting |
| **One-cycle learning rate** | Learning rate warms up, then decays to almost zero | Large steps early to learn fast, small steps late to fine-tune |
| **Mixed precision (bfloat16)** | Lower-precision maths on the GPU | About 2× faster with the same accuracy |
| **Data kept on the GPU** | The whole dataset (≈180 MB) stays in GPU memory | Avoids slow CPU data loading |

## 8. Engineering lessons

- **Time-budgeted training:** the script measures its own speed and works out how many epochs fit in an hour, instead of guessing.
- **Checkpoints and resume:** progress is saved every epoch, so a crash or sleep doesn't lose the run.
- **Reproducibility:** fixed random seeds, and every run's settings saved to `config.json`.
- **Environment setup:** I set up a conda environment with GPU PyTorch on Windows. Along the way I worked through a nearly full disk (by installing in stages), an older NVIDIA driver, and the laptop switching off the GPU on battery.
- **Reading results:** the confusion matrix and mistake gallery show *which* classes get confused, not just one overall accuracy number.

## 9. How to read the output graphs

After training, the script saves three pictures. Here's what each one means, using my actual run.

### 9.1 Training curves (`training_curves.png`)

![Training curves](runs/2026-12-07_03-43/training_curves.png)

There are three graphs side by side. Each shows one thing over time, from epoch 1 to epoch 296.

**Left: loss (how wrong the model is; lower is better)**
- Both lines drop fast in the first ~20 epochs (the model learns the easy patterns quickly), then keep falling slowly.
- The **training loss is above the validation loss the whole time**, which looks backwards. There are two reasons:
  1. Training photos are made harder on purpose (random crops and flips); validation photos are left clean.
  2. **Label smoothing** tells the model to be only 90% sure, never 100%. So even a perfect model can't get training loss below about **0.50**. That's why the blue line goes flat at exactly 0.50 at the end. Validation loss is measured without smoothing, so it can go lower (it ends at 0.24).

**Middle: accuracy (% of photos classified correctly; higher is better)**
- It goes from 47% after epoch 1, to about 90% by epoch 25, to **95.4%** validation accuracy at the best epoch (277).
- Train accuracy (blue) is above validation accuracy (orange) from epoch 3 onwards and reaches 100% at the end. This means the model has **started to memorise** the training photos. The gap of about 5% between the two lines shows how much better it does on photos it has seen than on new ones.
- The orange line is **jumpy** in the middle of training and **smooth** at the end. The third graph explains why.

**Right: learning rate (how big a step the model takes each time it adjusts its weights)**
- It **warms up** from almost 0 to 0.1 over the first ~45 epochs. Starting with big steps straight away can throw a fresh model off course.
- Then it **slowly cools down** to 0 by the end ("one-cycle" schedule).

**How the three graphs relate:**

| Learning rate is… | What happens to loss and accuracy | Like… |
|---|---|---|
| **High** (epochs ~45–150) | Validation accuracy stays at about 88–91% and jumps around a lot | Searching for a place on a map with big strides: you get to the right area fast, but keep overshooting |
| **Falling** (epochs ~150–250) | The jumps shrink and accuracy starts to climb again | Slowing down as you get close |
| **Near zero** (epochs 250–296) | Validation accuracy climbs from ~91% to **95%**, the line goes smooth, and the best epoch appears (277) | Small careful steps to settle into the exact spot |

**The biggest lesson from the graphs:** the last ~50 epochs, when the learning rate is tiny, gave the final **+4–5% accuracy**. If I had stopped at epoch 150 because the curve looked flat, I would have ended up with about 90% instead of 95%.

### 9.2 Confusion matrix (`confusion_matrix.png`)

![Confusion matrix](runs/2026-12-07_03-43/confusion_matrix.png)

A **confusion matrix** is a table that shows *what the model answered* for each *true class*. The test set has 1,000 photos of each class.

- **Rows** = the true class. **Columns** = what the model predicted.
- **The diagonal** (top-left to bottom-right, dark blue) counts the **correct** answers. For example, of 1,000 real cars, 979 were called "automobile".
- **Everything off the diagonal is a mistake**, and it shows *which* mistake. For example, the "cat" row has **55** under "dog": 55 cats were called dogs.

Overall accuracy is one number. The confusion matrix shows **where** the model goes wrong. The biggest mix-ups in my run:

| Confused pair | Mistakes (both directions) | Why it makes sense |
|---|---|---|
| **cat ↔ dog** | 55 + 58 = **113** | Both furry, four legs, similar faces and poses at 32×32 pixels |
| automobile ↔ truck | 14 + 17 = 31 | Both are vehicles with wheels, often on roads |
| airplane ↔ ship | 16 + 16 = 32 | Both often appear on a plain blue background (sky or sea) |
| bird ↔ frog / airplane | 18 / 15 | Small object on a green or sky background |

### 9.3 Mistake gallery (`mistakes.png`)

![Mistakes](runs/2026-12-07_03-43/mistakes.png)

This shows 24 test photos the model got wrong, each labelled with the **true** class and the **predicted** class. Looking at them helps tell a *bad model* apart from a *hard photo*. In my run, many mistakes make sense:

- **The background misled it:** an airplane photographed over water was called a "ship". The model partly learned "blue water = ship".
- **The object is tiny or barely visible:** a speck of an airplane in a pale sky, a dark bird on a black background.
- **Unusual examples:** an old black-and-white car was called a "truck", and a stealth-bomber-shaped airplane was called a "horse".

Some are hard even for a person at 32×32 pixels. Others, like the airplane over water, show what the model actually relies on.

---

## 10. My results

| | |
|---|---|
| **Test accuracy** | **95.01%** (random guessing would be 10%) |
| Best validation accuracy | 95.36%, at epoch 277 |
| Training time | 57 minutes, 296 epochs, on an RTX 4060 laptop GPU |
| Model size | 11.2 million parameters, trained from scratch (no pre-trained weights) |
| Best class | automobile: 97.9% |
| Worst class | cat: 89.4%, mostly confused with dog |

**What I noticed as a beginner:**

- **I didn't expect a laptop to get 95% in under an hour.** I thought machine learning needed huge servers. Keeping the data on the GPU and using mixed precision made a big difference: almost 300 epochs fit in one hour.
- **Cat vs dog was the hardest** (113 mix-ups), just as I'd have guessed as a person. At 32×32 pixels, a furry pet's face doesn't leave much to go on.
- **The model sometimes looks at the background, not the object.** An airplane over water was called a "ship". It learned shortcuts like "blue water = ship" along with the real shapes.
- **Train accuracy reached 100% but test accuracy was 95%.** At first 100% sounded great, but it means the model had partly memorised the training photos. The test score is the honest one, and that's why the test set is only used once at the end.
- **Training loss stayed higher than validation loss**, which confused me until I learned it's caused by label smoothing and augmentation, not a bug.
- **Patience paid off.** The validation curve looked stuck at about 90% for over 100 epochs, but once the learning rate dropped near the end it climbed to 95%.
- **Setup took real work too.** Getting PyTorch to see the GPU meant dealing with a full disk, an old driver and the laptop switching the GPU off on battery. That's part of real ML work as well.

**What I'd try next:**
- Compare a shorter run (`python train.py --minutes 15`) to see how much accuracy is lost.
- Try stronger augmentation to narrow the gap between train and test accuracy.
- Try a different model, or apply the same approach to my own photos.
