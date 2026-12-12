import torch
import torch.nn as nn
import torchvision

IMG = 96
IMG_DIM = 3 * IMG * IMG
TXT_DIM = 768

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class VQANetVLM(nn.Module):
    def __init__(self, num_classes=30, feat=256):
        super().__init__()
        try:
            rn = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        except Exception:
            rn = torchvision.models.resnet18(weights=None)
        rn.fc = nn.Identity()
        self.cnn = rn
        self.qfc = nn.Sequential(nn.Linear(TXT_DIM, 256), nn.ReLU(True))
        self.fuse = nn.Sequential(nn.Linear(512 + 256, feat), nn.ReLU(True))
        self.fc = nn.Linear(feat, num_classes)
        self.register_buffer("_mean", _MEAN)
        self.register_buffer("_std", _STD)

    def _encode(self, x):
        b = x.shape[0]
        img = x[:, :IMG_DIM].view(b, 3, IMG, IMG)
        img = (img - self._mean) / self._std
        txt = x[:, IMG_DIM:IMG_DIM + TXT_DIM]
        vfeat = self.cnn(img)
        qfeat = self.qfc(txt)
        return self.fuse(torch.cat([vfeat, qfeat], dim=1))

    def forward(self, x):
        return self.fc(self._encode(x))
