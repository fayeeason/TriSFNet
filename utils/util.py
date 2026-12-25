import contextlib
import io
import numpy as np
import torch
import torch.nn.functional as F
from skimage.io import imread

from models.network_udncnn import SerialFusionNet, AblationNet, BaselineDnCNN

SWITCHES = {
    "1D": (1, 0, 0), "2U": (0, 1, 0), "3DF": (1, 0, 1),
    "4UF": (0, 1, 1), "5DU": (1, 1, 0), "6ALL": (1, 1, 1),
}

def make_model(variant):
    with contextlib.redirect_stdout(io.StringIO()):
        if variant == "main":
            return SerialFusionNet()
        if variant == "dncnn":
            return BaselineDnCNN()
        return AblationNet(*SWITCHES[variant])

def device_for(name):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)

def make_input(path, sigma):
    arr = imread(str(path))
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"Expected one 8-bit grayscale image: {path}")
    clean = arr.astype(np.float32) / 255.0
    noisy = (clean + np.random.RandomState(0).normal(0, sigma / 255.0, clean.shape)).astype(np.float32)
    return clean, noisy

@torch.inference_mode()
def predict(model, noisy, device):
    h, w = noisy.shape
    x = torch.from_numpy(noisy)[None, None].to(device)
    ph, pw = (-h) % 16, (-w) % 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return model(x)[0, 0, :h, :w].cpu().numpy()
