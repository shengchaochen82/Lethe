import torch
import torch.nn as nn


def _block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNetBackbone(nn.Module):
    def __init__(self, in_ch=3, c=32):
        super().__init__()
        self.enc1 = _block(in_ch, c)
        self.enc2 = _block(c, c * 2)
        self.enc3 = _block(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _block(c * 4, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = _block(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = _block(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = _block(c * 2, c)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        b = self.bottleneck(self.pool(s3))
        d3 = self.dec3(torch.cat([self.up3(b), s3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))
        return d1


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, c=32):
        super().__init__()
        self.base = UNetBackbone(in_ch, c)
        self.head = nn.Conv2d(c, out_ch, 1)

    def forward(self, x):
        return self.head(self.base(x))
