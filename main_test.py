import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from skimage.io import imsave
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.util import SWITCHES, device_for, make_input, make_model, predict

def evaluate(a):
    dev = device_for(a.device)
    model = make_model(a.variant)
    model.load_state_dict(torch.load(a.weights, weights_only=True, map_location="cpu"), strict=True)
    model.to(dev).eval()
    paths = [a.data] if a.data.is_file() else sorted(
        p for p in a.data.iterdir() if p.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg"})
    if not paths:
        raise ValueError(f"No images in {a.data}")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in paths:
        clean, noisy = make_input(path, a.sigma)
        result = predict(model, noisy, dev)
        psnr = peak_signal_noise_ratio(clean, result, data_range=1.0)
        ssim = structural_similarity(clean, result, data_range=1.0)
        rows.append((path.name, psnr, ssim))
        print(f"{path.name}\t{psnr:.4f}\t{ssim:.4f}")
        if a.out:
            pixels = (np.clip(result, 0, 1) * 255).astype(np.uint8)
            imsave(str(a.out / (path.stem + "_denoised.png")), pixels, check_contrast=False)
    avg = np.mean([row[1:] for row in rows], axis=0)
    print(f"mean ({len(rows)})\t{avg[0]:.4f}\t{avg[1]:.4f}")
    if a.out:
        with (a.out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(("image", "PSNR_dB", "SSIM"))
            w.writerows(rows + [("mean", *avg)])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", type=int, required=True)
    parser.add_argument("--variant", choices=("main", "dncnn", *SWITCHES), default="main")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "Set12", help="image file or directory")
    parser.add_argument("--weights", type=Path, default=ROOT / "model.pt", help="model state_dict")
    parser.add_argument("--out", type=Path, help="optional output directory")
    a = parser.parse_args()
    if a.sigma < 0:
        parser.error("sigma must be non-negative")
    evaluate(a)

if __name__ == "__main__":
    main()
