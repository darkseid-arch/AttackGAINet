"""VGG16 backbone for GFANet.

Self-contained implementation that only depends on PyTorch, so the repository
can be used without torchvision.  The feature maps from five stages are
returned to support the shallow/deep feature fusion used by FCA.
"""

import torch.nn as nn

# VGG16 architecture: 'M' denotes a max-pooling layer.
VGG16_CFG = [
    64, 64, "M",
    128, 128, "M",
    256, 256, 256, "M",
    512, 512, 512, "M",
    512, 512, 512, "M",
]


def _make_layers(cfg, in_channels=3, batch_norm=False):
    """Build a convolutional feature extractor from a layer configuration."""
    layers = []
    for value in cfg:
        if value == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv = nn.Conv2d(in_channels, value, kernel_size=3, padding=1)
            if batch_norm:
                layers.extend([conv, nn.BatchNorm2d(value), nn.ReLU(inplace=True)])
            else:
                layers.extend([conv, nn.ReLU(inplace=True)])
            in_channels = value
    return nn.Sequential(*layers)


class VGG16Backbone(nn.Module):
    """VGG16 encoder returning multi-scale feature maps.

    Returns five feature maps with channels ``[64, 128, 256, 512, 512]`` at
    resolutions ``1/2, 1/4, 1/8, 1/16, 1/32`` of the input, respectively.
    """

    # Layer boundaries of VGG16 features (conv+relu pairs and max-pool).
    _STAGE_SLICES = [(0, 5), (5, 10), (10, 17), (17, 24), (24, 31)]

    def __init__(self, in_channels=3, batch_norm=False):
        super().__init__()
        features = _make_layers(VGG16_CFG, in_channels, batch_norm)
        self.stages = nn.ModuleList(
            [nn.Sequential(*features[start:end]) for start, end in self._STAGE_SLICES]
        )
        self.out_channels = [64, 128, 256, 512, 512]

    def forward(self, x):
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats
