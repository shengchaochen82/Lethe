import torch.nn as nn


class _Base(nn.Module):
    def __init__(self, in_ch=1, c=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, c, 3, padding=1), nn.BatchNorm3d(c), nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(c, 2 * c, 3, padding=1), nn.BatchNorm3d(2 * c), nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(2 * c, 4 * c, 3, padding=1), nn.BatchNorm3d(4 * c), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.out_dim = 4 * c

    def forward(self, x):
        return self.net(x)


class CNN3D(nn.Module):
    def __init__(self, in_ch=1, num_classes=2, c=32):
        super().__init__()
        self.base = _Base(in_ch, c)
        self.fc = nn.Linear(self.base.out_dim, num_classes)

    def forward(self, x):
        return self.fc(self.base(x))
