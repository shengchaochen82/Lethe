import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet import UNetBackbone


class RegUNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.base = UNetBackbone(in_ch=2, c=c)
        self._flow = nn.Conv2d(c, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self._flow.weight); nn.init.zeros_(self._flow.bias)

    def forward(self, x):
        moving = x[:, 0:1]
        feat = self.base(x)
        flow = self._flow(feat)
        N, _, H, W = moving.shape

        ys = torch.linspace(-1, 1, H, device=x.device)
        xs = torch.linspace(-1, 1, W, device=x.device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1)[None].repeat(N, 1, 1, 1)

        off = torch.stack([flow[:, 1] / (W / 2), flow[:, 0] / (H / 2)], dim=-1)
        warped = F.grid_sample(moving, base_grid + off, mode="bilinear",
                               padding_mode="border", align_corners=True)


        return torch.logit(warped.clamp(1e-4, 1 - 1e-4))
