"""Grayscale faces of 256 by 256 pixels (Karras et al., 2019) and their masked, noisy measurements, from the archive of
Ehrhardt, Mukherjee and Wong (2026)."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import torch
from PIL import Image
from projorg import datadir

from lift.utils.download import fetch


def load_faces(folder: str, seed: int, noise: float = 0.03) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The images in ``training_data`` (1,000) or ``test_data`` (20), their measurements, and the mask."""
    with zipfile.ZipFile(fetch("icnn_primal_dual.zip", datadir("faces"))) as archive:
        names = sorted(name for name in archive.namelist() if f"/{folder}/" in name and name.endswith(".png"))
        images = [np.float32(np.asarray(Image.open(archive.open(name)).convert("L")) / 255.0) for name in names]
        mask_name, = (name for name in archive.namelist() if name.endswith("/data/mask.npy"))
        mask = torch.load(io.BytesIO(archive.read(mask_name)), map_location="cpu")  # a tensor despite its name
    clean = torch.from_numpy(np.stack(images))[:, None]
    generator = torch.Generator().manual_seed(seed)
    return clean, mask * clean + noise * torch.randn(clean.shape, generator=generator), mask
