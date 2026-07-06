from __future__ import annotations
from pathlib import Path
import random
import imageio.v2 as imageio
import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else torch.device(value)
    # Tiny recurrent models are much slower on CPU when PyTorch launches a
    # large thread pool for every small matrix multiplication.
    if device.type == "cpu":
        torch.set_num_threads(1)
    return device


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_gif(frames, path: str | Path, fps: int = 6) -> None:
    frames = [np.asarray(x, dtype=np.uint8) for x in frames]
    imageio.mimsave(path, frames, duration=1000 / fps, loop=0)
