import os
import torch
from typing import Optional

from .mobilenet import BinaryMobileNetV2


def load_binary_model(path: str, device: torch.device) -> Optional[BinaryMobileNetV2]:
    """Load a BinaryMobileNetV2 from `path` onto `device`, or return None."""
    if not os.path.exists(path):
        return None
    model = BinaryMobileNetV2(pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model.to(device)


__all__ = ["BinaryMobileNetV2", "load_binary_model"]
