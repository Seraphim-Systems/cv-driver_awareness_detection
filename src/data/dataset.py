"""
PyTorch Dataset for the eye and yawn classifiers.
Loads images from a directory structure:

  data/processed/eye/open/   → label 0
  data/processed/eye/closed/ → label 1

  data/processed/yawn/not_yawning/ → label 0
  data/processed/yawn/yawning/     → label 1
"""
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

import config

_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((config.DL_IMAGE_SIZE + 16, config.DL_IMAGE_SIZE + 16)),
    transforms.RandomCrop(config.DL_IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    # No vertical flip — an upside-down eye/mouth is not a valid sample.
    # RandomAffine: degrees simulates head tilt (drooping), shear simulates
    # slight off-axis camera angle, scale handles natural head-distance variation.
    transforms.RandomAffine(degrees=20, shear=8, scale=(0.90, 1.10)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.05),
    transforms.RandomGrayscale(p=0.10),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
    # Larger erasing window to simulate a hand partially covering the
    # face / mouth (e.g. the natural yawn-cover gesture in training data).
    transforms.RandomErasing(p=0.25, scale=(0.05, 0.30), ratio=(0.3, 3.3)),
])

_VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((config.DL_IMAGE_SIZE, config.DL_IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

_ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_images(root: str) -> list[tuple[str, int]]:
    """
    Walk *root* expecting two subdirectories (negative class, positive class)
    sorted alphabetically. Returns list of (path, label) tuples.
    """
    samples = []
    classes = sorted([d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d))])
    if len(classes) != 2:
        raise ValueError(
            f"Expected exactly 2 subdirectories in {root}, found: {classes}"
        )
    for label, cls_name in enumerate(classes):
        cls_dir = os.path.join(root, cls_name)
        for fname in os.listdir(cls_dir):
            if os.path.splitext(fname)[1].lower() in _ALLOWED_EXT:
                samples.append((os.path.join(cls_dir, fname), label))
    return samples


class FatigueCropDataset(Dataset):
    def __init__(self, root: str, train: bool = True):
        """
        Parameters
        ----------
        root  : path to the class-folder root (e.g. data/processed/eye)
        train : use augmented transform if True, else validation transform
        """
        self._samples = _find_images(root)
        self._transform = _TRAIN_TRANSFORM if train else _VAL_TRANSFORM

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self._samples[idx]
        img = Image.open(path).convert("RGB")
        return self._transform(img), label

    @property
    def num_samples(self) -> dict[int, int]:
        from collections import Counter
        return dict(Counter(lbl for _, lbl in self._samples))
