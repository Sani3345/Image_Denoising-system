"""Paired DND-style dataset loader with 192x192 random training patches."""
from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def find_pairs(root):
    root = Path(root)
    noisy_dir = next((root / n for n in ("noisy", "noisy_images", "input") if (root / n).is_dir()), None)
    clean_dir = next((root / n for n in ("clean", "clean_images", "ground_truth", "gt", "target") if (root / n).is_dir()), None)
    if noisy_dir is None or clean_dir is None:
        raise FileNotFoundError(
            "Expected paired folders such as DATASET/noisy and DATASET/clean "
            "(also accepts noisy_images/clean_images or input/target)."
        )
    clean_by_stem = {}
    for p in clean_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            clean_by_stem.setdefault(p.stem.lower(), p)
    pairs = []
    for noisy in sorted(p for p in noisy_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        clean = clean_by_stem.get(noisy.stem.lower())
        if clean:
            pairs.append((noisy, clean))
    if not pairs:
        raise RuntimeError("No noisy/clean image pairs matched by filename.")
    return pairs


class DNDPairedDataset(Dataset):
    def __init__(self, pairs, patch_size=192, training=True, patches_per_image=8):
        self.pairs = list(pairs)
        self.patch_size = patch_size
        self.training = training
        self.patches_per_image = patches_per_image

    def __len__(self):
        return len(self.pairs) * self.patches_per_image if self.training else len(self.pairs)

    def __getitem__(self, index):
        noisy_path, clean_path = self.pairs[index % len(self.pairs)]
        noisy = TF.to_tensor(Image.open(noisy_path).convert("RGB"))
        clean = TF.to_tensor(Image.open(clean_path).convert("RGB"))
        h = min(noisy.shape[1], clean.shape[1])
        w = min(noisy.shape[2], clean.shape[2])
        noisy, clean = noisy[:, :h, :w], clean[:, :h, :w]

        if self.training:
            ps = self.patch_size
            if h < ps or w < ps:
                scale = max(ps / h, ps / w)
                nh, nw = max(ps, round(h * scale)), max(ps, round(w * scale))
                noisy = TF.resize(noisy, [nh, nw])
                clean = TF.resize(clean, [nh, nw])
                h, w = nh, nw
            top, left = random.randint(0, h - ps), random.randint(0, w - ps)
            noisy = noisy[:, top:top + ps, left:left + ps]
            clean = clean[:, top:top + ps, left:left + ps]
            if random.random() < 0.5:
                noisy, clean = noisy.flip(-1), clean.flip(-1)
            if random.random() < 0.5:
                noisy, clean = noisy.flip(-2), clean.flip(-2)
            turns = random.randint(0, 3)
            noisy, clean = torch.rot90(noisy, turns, (-2, -1)), torch.rot90(clean, turns, (-2, -1))
        else:
            h, w = noisy.shape[-2:]
            crop_h, crop_w = h - h % 16, w - w % 16
            top, left = (h - crop_h) // 2, (w - crop_w) // 2
            noisy = noisy[:, top:top + crop_h, left:left + crop_w]
            clean = clean[:, top:top + crop_h, left:left + crop_w]
        return noisy, clean
