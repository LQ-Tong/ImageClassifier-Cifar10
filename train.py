"""
Train a ResNet-18 from scratch on CIFAR-10 within a fixed time budget (default: 60 minutes).

Run:   python train.py                 (about 1 hour on an RTX 4060)
       python train.py --minutes 20    (shorter run)
       python train.py --smoke         (2-minute sanity check, works on CPU too)
Resume after an interruption:
       python train.py --resume runs/<run-folder>/last.pt

Everything the run produces (checkpoints, plots, metrics, results.md) is saved in runs/<date_time>/.
"""
import argparse
import csv
import json
import math
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------------------------
# 1. Data: the whole dataset fits on the GPU (about 180 MB), so we keep it there and do the
#    augmentation on the GPU too. That avoids slow CPU data loading (a common problem on Windows).
# ----------------------------------------------------------------------------------------------
def load_cifar10(data_dir, device, val_size=5000, seed=0, subset=None):
    from torchvision.datasets import CIFAR10

    train = CIFAR10(data_dir, train=True, download=True)
    test = CIFAR10(data_dir, train=False, download=True)

    def to_tensor(ds):
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)  # (N, 3, 32, 32) in [0, 1]
        x = (x - MEAN) / STD
        y = torch.tensor(ds.targets, dtype=torch.long)
        return x, y

    x_all, y_all = to_tensor(train)
    x_test, y_test = to_tensor(test)

    # Hold out a validation set from the training data. We pick the best model on validation and
    # only touch the test set once, at the very end. This is the honest way to report results.
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x_all), generator=g)
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    if subset:  # only for --smoke runs
        x_train, y_train = x_train[:subset], y_train[:subset]
        x_val, y_val = x_val[: subset // 4], y_val[: subset // 4]
        x_test, y_test = x_test[: subset // 4], y_test[: subset // 4]

    return [t.to(device) for t in (x_train, y_train, x_val, y_val, x_test, y_test)]


def augment(x):
    """Random crop (pad 4 pixels, crop back to 32x32) and random horizontal flip, on the GPU."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dx = torch.randint(0, 9, (n,), device=x.device)
    dy = torch.randint(0, 9, (n,), device=x.device)
    rows = (dy.view(-1, 1) + torch.arange(32, device=x.device)).view(n, 1, 32, 1).expand(n, 3, 32, 40)
    padded = padded.gather(2, rows)
    cols = (dx.view(-1, 1) + torch.arange(32, device=x.device)).view(n, 1, 1, 32).expand(n, 3, 32, 32)
    return padded.gather(3, cols)


# ----------------------------------------------------------------------------------------------
# 2. Model: ResNet-18, adapted for small 32x32 images (3x3 first conv, no max-pool).
#    "Residual" means each block adds its input back to its output: out = F(x) + x.
#    These skip connections let gradients flow through deep networks.
# ----------------------------------------------------------------------------------------------
class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:  # match shapes so we can add x back
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self, num_classes=10, width=64):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.layers = nn.Sequential(
            BasicBlock(w, w), BasicBlock(w, w),                    # 32x32
            BasicBlock(w, 2 * w, 2), BasicBlock(2 * w, 2 * w),     # 16x16
            BasicBlock(2 * w, 4 * w, 2), BasicBlock(4 * w, 4 * w), # 8x8
            BasicBlock(4 * w, 8 * w, 2), BasicBlock(8 * w, 8 * w), # 4x4
        )
        self.head = nn.Linear(8 * w, num_classes)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


# ----------------------------------------------------------------------------------------------
# 3. Training helpers
# ----------------------------------------------------------------------------------------------
def autocast_ctx(device):
    # Mixed precision: bfloat16 math on the GPU is roughly 2x faster and uses less memory.
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def train_steps(model, opt, sched, x, y, batch_size, device, max_steps=None):
    model.train()
    perm = torch.randperm(len(x), device=x.device)
    total_loss, correct, seen = 0.0, 0, 0
    steps = len(x) // batch_size
    if max_steps:
        steps = min(steps, max_steps)
    for i in range(steps):
        idx = perm[i * batch_size:(i + 1) * batch_size]
        xb = augment(x[idx]).contiguous(memory_format=torch.channels_last)
        yb = y[idx]
        with autocast_ctx(device):
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        total_loss += loss.item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        seen += len(yb)
    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model, x, y, device, batch_size=1000):
    model.eval()
    total_loss, preds = 0.0, []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].contiguous(memory_format=torch.channels_last)
        with autocast_ctx(device):
            logits = model(xb)
        total_loss += F.cross_entropy(logits.float(), y[i:i + batch_size], reduction="sum").item()
        preds.append(logits.argmax(1))
    preds = torch.cat(preds)
    return total_loss / len(x), (preds == y).float().mean().item(), preds


def make_model_and_opt(args, device, total_steps):
    model = ResNet18(width=args.width).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    # One-cycle schedule: learning rate warms up, then slowly decays to almost zero by the end.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.15)
    return model, opt, sched


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s"


# ----------------------------------------------------------------------------------------------
# 4. Reports: plots and a results.md you can paste into your README
# ----------------------------------------------------------------------------------------------
def save_reports(run_dir, history, test_acc, test_loss, preds, y_test, x_test, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [100 * h["train_acc"] for h in history], label="train (augmented)")
    ax[1].plot(ep, [100 * h["val_acc"] for h in history], label="validation")
    ax[1].set_title("Accuracy (%)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    ax[2].plot(ep, [h["lr"] for h in history])
    ax[2].set_title("Learning rate (one-cycle)"); ax[2].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(os.path.join(run_dir, "training_curves.png"), dpi=120); plt.close(fig)

    p, t = preds.cpu().numpy(), y_test.cpu().numpy()
    cm = np.zeros((10, 10), dtype=int)
    for a, b in zip(t, p):
        cm[a, b] += 1
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Confusion matrix (test accuracy {100 * test_acc:.2f}%)")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(os.path.join(run_dir, "confusion_matrix.png"), dpi=120); plt.close(fig)

    wrong = np.where(p != t)[0][:24]
    if len(wrong):
        imgs = (x_test[wrong].cpu() * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy()
        fig, axes = plt.subplots(3, 8, figsize=(14, 6))
        for k, axk in enumerate(axes.flat):
            axk.axis("off")
            if k < len(wrong):
                axk.imshow(imgs[k])
                axk.set_title(f"true: {CLASSES[t[wrong[k]]]}\npred: {CLASSES[p[wrong[k]]]}", fontsize=8)
        fig.suptitle("Mistakes on the test set"); fig.tight_layout()
        fig.savefig(os.path.join(run_dir, "mistakes.png"), dpi=120); plt.close(fig)

    per_class = {CLASSES[c]: float(cm[c, c] / max(cm[c].sum(), 1)) for c in range(10)}
    summary = {**info, "test_accuracy": test_acc, "test_loss": test_loss, "per_class_accuracy": per_class}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "# Results: ResNet-18 on CIFAR-10 (trained from scratch)", "",
        f"- **Test accuracy:** {100 * test_acc:.2f}%",
        f"- **Best validation accuracy:** {100 * info['best_val_acc']:.2f}% (epoch {info['best_epoch']})",
        f"- **Training time:** {info['train_time']} on {info['device_name']}",
        f"- **Epochs:** {info['epochs']}, batch size {info['batch_size']}, max learning rate {info['lr']}",
        f"- **Parameters:** {info['params'] / 1e6:.1f} M", "",
        "| Class | Test accuracy |", "|---|---|",
        *[f"| {k} | {100 * v:.1f}% |" for k, v in sorted(per_class.items(), key=lambda kv: kv[1])], "",
        "![Training curves](training_curves.png)", "", "![Confusion matrix](confusion_matrix.png)", "",
    ]
    if len(wrong):
        lines += ["![Mistakes](mistakes.png)", ""]
    with open(os.path.join(run_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ----------------------------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60, help="training time budget")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--width", type=int, default=64, help="channel width (64 = standard ResNet-18)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--resume", default=None, help="path to a last.pt checkpoint")
    ap.add_argument("--smoke", action="store_true", help="tiny 2-minute run to check everything works")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.smoke:
        args.minutes, args.width, args.batch_size = min(args.minutes, 1.0), 16, 128
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device_name}")
    if device.type == "cpu" and not args.smoke:
        print("WARNING: no GPU found. Check that you installed the CUDA build of PyTorch (see README).")
    torch.backends.cudnn.benchmark = True

    print("Loading CIFAR-10 (downloads ~170 MB the first time)...")
    x_train, y_train, x_val, y_val, x_test, y_test = load_cifar10(
        args.data_dir, device, subset=2000 if args.smoke else None)
    steps_per_epoch = len(x_train) // args.batch_size
    print(f"Train {len(x_train)}, validation {len(x_val)}, test {len(x_test)} images, {steps_per_epoch} steps per epoch")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        run_dir = os.path.dirname(args.resume)
        args.__dict__.update({k: v for k, v in ckpt["args"].items() if k not in ("resume",)})
        total_epochs = ckpt["total_epochs"]
        model, opt, sched = make_model_and_opt(args, device, total_epochs * steps_per_epoch)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"]); sched.load_state_dict(ckpt["sched"])
        history, start_epoch = ckpt["history"], ckpt["epoch"] + 1
        best_val_acc, best_epoch, elapsed_before = ckpt["best_val_acc"], ckpt["best_epoch"], ckpt["elapsed"]
        print(f"Resuming {run_dir} at epoch {start_epoch}/{total_epochs}")
    else:
        run_dir = os.path.join(args.out, datetime.now().strftime("%Y-%m-%d_%H-%M"))
        os.makedirs(run_dir, exist_ok=True)

        # Benchmark: time a few training steps to work out how many epochs fit in the budget.
        bench_model, bench_opt, _ = make_model_and_opt(args, device, 10_000)
        train_steps(bench_model, bench_opt, None, x_train, y_train, args.batch_size, device, max_steps=5)  # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        n_bench = 30 if not args.smoke else 5
        train_steps(bench_model, bench_opt, None, x_train, y_train, args.batch_size, device, max_steps=n_bench)
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_time = (time.time() - t0) / n_bench
        t0 = time.time(); evaluate(bench_model, x_val, y_val, device); eval_time = time.time() - t0
        del bench_model, bench_opt
        epoch_time = steps_per_epoch * step_time + eval_time
        total_epochs = max(1, int(args.minutes * 60 * 0.95 / epoch_time))
        print(f"Benchmark: {1000 * step_time:.0f} ms/step, ~{epoch_time:.1f} s/epoch -> {total_epochs} epochs "
              f"in about {args.minutes:.0f} min")

        torch.manual_seed(args.seed)
        model, opt, sched = make_model_and_opt(args, device, total_epochs * steps_per_epoch)
        history, start_epoch, best_val_acc, best_epoch, elapsed_before = [], 1, 0.0, 0, 0.0
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({**vars(args), "total_epochs": total_epochs, "device": device_name}, f, indent=2)

    params = sum(p.numel() for p in model.parameters())
    print(f"Model: ResNet-18 ({params / 1e6:.1f} M parameters). Saving to {run_dir}\n")
    print(f"{'epoch':>9} | {'train loss':>10} | {'train acc':>9} | {'val loss':>8} | {'val acc':>7} | {'lr':>7} | {'elapsed':>9} | {'ETA':>9}")

    start = time.time()
    metrics_path = os.path.join(run_dir, "metrics.csv")
    try:
        for epoch in range(start_epoch, total_epochs + 1):
            lr = opt.param_groups[0]["lr"]
            tr_loss, tr_acc = train_steps(model, opt, sched, x_train, y_train, args.batch_size, device)
            va_loss, va_acc, _ = evaluate(model, x_val, y_val, device)
            elapsed = elapsed_before + time.time() - start
            done = epoch - start_epoch + 1
            eta = (time.time() - start) / done * (total_epochs - epoch)
            history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc, lr=lr, elapsed=elapsed))
            star = ""
            if va_acc > best_val_acc:
                best_val_acc, best_epoch, star = va_acc, epoch, " *best"
                torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
            print(f"{epoch:>4}/{total_epochs:<4} | {tr_loss:>10.4f} | {100 * tr_acc:>8.2f}% | {va_loss:>8.4f} | {100 * va_acc:>6.2f}% | "
                  f"{lr:>7.4f} | {fmt_time(elapsed):>9} | {fmt_time(eta):>9}{star}", flush=True)
            with open(metrics_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(history[0].keys())); w.writeheader(); w.writerows(history)
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                            total_epochs=total_epochs, history=history, best_val_acc=best_val_acc, best_epoch=best_epoch,
                            elapsed=elapsed, args={k: v for k, v in vars(args).items()}),
                       os.path.join(run_dir, "last.pt"))
    except KeyboardInterrupt:
        print(f"\nStopped early. Resume later with:  python train.py --resume {os.path.join(run_dir, 'last.pt')}")
        if not history:
            return

    # Final, one-time evaluation of the best checkpoint on the untouched test set.
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    te_loss, te_acc, preds = evaluate(model, x_test, y_test, device)
    info = dict(device_name=device_name, epochs=history[-1]["epoch"], batch_size=args.batch_size, lr=args.lr,
                params=params, best_val_acc=best_val_acc, best_epoch=best_epoch, train_time=fmt_time(history[-1]["elapsed"]))
    save_reports(run_dir, history, te_acc, te_loss, preds, y_test, x_test, info)
    print(f"\nDone. Test accuracy: {100 * te_acc:.2f}%  (best validation {100 * best_val_acc:.2f}% at epoch {best_epoch})")
    print(f"Plots, metrics and results.md are in {run_dir}")


if __name__ == "__main__":
    main()
