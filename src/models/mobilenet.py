"""
MobileNetV2-based binary image classifier.
Used for both eye state (open/closed) and yawn detection.

The same architecture is shared; the saved weights differ per task.
"""
import torch
import torch.nn as nn
from torchvision import models


class BinaryMobileNetV2(nn.Module):
    """
    MobileNetV2 with replaced classifier head for binary classification.
    Output is a single logit (use sigmoid for probability).
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        # Replace the classifier
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return probability in [0, 1] via sigmoid."""
        return torch.sigmoid(self.forward(x))
