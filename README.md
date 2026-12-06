# Side project: ResNet-18 on CIFAR-10, trained from scratch in 1 hour

An image classifier that learns to recognise 10 kinds of objects (planes, cars, birds, cats…) from 50,000 small photos. It trains on my laptop GPU (RTX 4060) for a fixed one-hour budget.

**Expected result:** about 93–95% test accuracy (depends on how many epochs fit in the hour). Random guessing gets 10%.

📘 **[What I learned from this project](LEARNINGS.md)**: how the classifier works, a flowchart mapped to the code, the libraries used and why.

## What this project shows
- Training a deep convolutional network (ResNet-18, 11 M parameters) on a GPU with PyTorch
- Honest evaluation: a validation set picks the best model, and the test set is used **once** at the end
- Modern training tricks: data augmentation, mixed precision (bfloat16), one-cycle learning-rate schedule, label smoothing, weight decay
- Engineering: time-budgeted training, checkpoints and resume, logged metrics, automatic plots

## How to run (Windows, conda)

**1. Create the environment** (Anaconda Prompt, or any terminal where `conda` works). This installs the GPU (CUDA) build of PyTorch:
```
conda create -n project2-cifar10 python=3.12 pytorch-gpu torchvision numpy matplotlib
conda activate project2-cifar10
```
If conda reports `nothing provides __cuda`, your NVIDIA driver is older than the CUDA build. Update the driver, or run `set CONDA_OVERRIDE_CUDA=12.9` (PowerShell: `$env:CONDA_OVERRIDE_CUDA="12.9"`) before `conda create`. The install needs roughly 15–20 GB of free disk space while it runs.

**2. Check the GPU is visible:**
```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
It should print `True NVIDIA GeForce RTX 4060 Laptop GPU`. If it prints `False`, plug in the charger: on battery the laptop may switch the GPU off.

**3. Quick test (1–2 minutes):**
```
python train.py --smoke
```

**4. The real run (about 1 hour):**
```
python train.py
```
Before starting: plug in the charger, set Windows power mode to **Best performance**, and stop the laptop sleeping (Settings → System → Power → Screen and sleep → "Never" while plugged in). The first run downloads the dataset (~170 MB).

Use `--minutes 30` for a shorter run. If it stops (Ctrl+C, crash, sleep), continue with:
```
python train.py --resume runs/<run-folder>/last.pt
```

## What you'll see
At the start, the script times a few training steps and works out how many epochs fit in the hour. Then one line per epoch:
```
    epoch | train loss | train acc | val loss | val acc |      lr |   elapsed |       ETA
   1/90   |     1.9312 |    35.10% |   1.4010 |  49.80% |  0.0042 |  0h00m40s |  0h59m20s *best
```
Training loss stays *above* validation loss for the whole run. That's normal: training images are randomly cropped and flipped, and label smoothing keeps training loss from going below about 0.5. Validation accuracy jumps around while the learning rate is high, and climbs steadily in the last part of the run.

## Output (in `runs/<date_time>/`)
| File | What it is |
|---|---|
| `results.md` | Summary table: paste into this README |
| `training_curves.png` | Loss, accuracy and learning rate per epoch |
| `confusion_matrix.png` | Which classes get confused with which |
| `mistakes.png` | Test images the model got wrong |
| `metrics.csv`, `summary.json`, `config.json` | Raw numbers and settings |
| `best.pt`, `last.pt` | Model checkpoints (git-ignored, too big for GitHub) |

## Results
_Paste your `results.md` here after the run._

## Questions to answer after the run (good interview practice)
1. Which two classes does the model confuse most? Look at `mistakes.png`: why might that be?
2. Why do we keep a separate validation set instead of choosing the best epoch on the test set?
3. What does the learning-rate curve look like, and why warm up and then decay?
4. Try `python train.py --minutes 15`. How much accuracy do you lose for a 4x shorter run?
