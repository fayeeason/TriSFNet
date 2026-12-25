import argparse
import csv
import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.data_generator import DenoisingDataset, datagenerator
from utils.util import SWITCHES, device_for, make_model

def train(a):
    dev = device_for(a.device)
    if a.out is None:
        a.out = ROOT / "runs" / f"train_{a.variant}_s{a.sigma}"
    data = a.data or ROOT / "data" / "train"
    epochs = a.epochs or 110
    if not list(data.glob("*.png")):
        raise ValueError(f"No training PNGs in {data}")
    if a.seed is not None:
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
    model = make_model(a.variant).to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    start = 0
    if a.resume:
        ck = torch.load(a.resume, weights_only=True, map_location=dev)
        if ck["variant"] != a.variant or ck["sigma"] != a.sigma or ck["lr"] != a.lr:
            raise ValueError("Resume using the same variant, sigma and starting learning rate")
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        start = ck["epoch"]
    if epochs <= start:
        raise ValueError("epochs is the total target, including completed epochs")
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "training.csv").open("x", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(("epoch", "batches", "mean_batch_half_sse", "lr"))
        for epoch in range(start, epochs):
            lr = a.lr * 0.2 ** sum(epoch >= m for m in (30, 60, 90))
            for group in opt.param_groups:
                group["lr"] = lr
            patches = datagenerator(str(data)).astype("float32") / 255.0
            dataset = DenoisingDataset(torch.from_numpy(patches.transpose(0, 3, 1, 2)), a.sigma)
            loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=True, drop_last=True,
                                num_workers=a.workers)
            if len(loader) == 0:
                raise ValueError("Not enough image patches for one full batch")
            total = 0.0
            for step, (noisy, clean) in enumerate(loader, 1):
                opt.zero_grad()
                pred = model(noisy.to(dev))
                loss = F.mse_loss(pred, clean.to(dev), reduction="sum") / 2
                if not math.isfinite(loss.item()):
                    raise ValueError("Training loss is not finite")
                loss.backward()
                opt.step()
                total += loss.item()
                if a.max_batches and step >= a.max_batches:
                    break
            log.writerow((epoch + 1, step, total / step, lr))
            f.flush()
            print(f"epoch {epoch + 1}, batches {step}, mean batch loss {total / step:.6f}")
            torch.save(model.state_dict(), a.out / f"model_{epoch+1:03}.pt")
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch+1,
                            variant=a.variant, sigma=a.sigma, lr=a.lr), a.out / "resume.pt")
    torch.save(model.state_dict(), ROOT / "model.pt")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", type=int, required=True)
    parser.add_argument("--variant", choices=("main", "dncnn", *SWITCHES), default="main")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-batches", type=int, help="limit each epoch for a smoke test")
    a = parser.parse_args()
    if a.sigma < 0:
        parser.error("sigma must be non-negative")
    train(a)

if __name__ == "__main__":
    main()
