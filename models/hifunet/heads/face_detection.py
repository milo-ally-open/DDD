import torch.nn.functional as F
from torch import nn


def _tower(in_channels, hidden_channels, depth=2):
    groups = 8 if hidden_channels % 8 == 0 else 1
    layers = []
    for index in range(depth):
        channels = in_channels if index == 0 else hidden_channels
        layers.extend(
            [
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=3,
                    padding=1,
                    groups=channels,
                    bias=False,
                ),
                nn.GroupNorm(groups if channels % groups == 0 else 1, channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
                nn.GroupNorm(groups, hidden_channels),
                nn.ReLU(inplace=True),
            ]
        )
    return nn.Sequential(*layers)


class FaceDetectionHead(nn.Module):
    """Shared anchor-free head with depthwise-separable prediction towers."""

    def __init__(self, in_channels=128, hidden_channels=128, num_classes=2):
        super().__init__()
        self.classification_tower = _tower(in_channels, hidden_channels)
        self.regression_tower = _tower(in_channels, hidden_channels)
        self.classifier = nn.Conv2d(hidden_channels, num_classes, kernel_size=3, padding=1)
        self.box_regressor = nn.Conv2d(hidden_channels, 4, kernel_size=3, padding=1)
        nn.init.constant_(self.classifier.bias, -4.595)

    def forward(self, features):
        predictions = []
        for feature in features:
            class_logits = self.classifier(self.classification_tower(feature))
            box_distances = F.softplus(self.box_regressor(self.regression_tower(feature)))
            predictions.append(
                {
                    "class_logits": class_logits,
                    "box_distances": box_distances,
                }
            )
        return predictions
