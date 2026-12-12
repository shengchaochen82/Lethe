import torch
import torch.nn as nn

IMG = 64
SEQ = 20
VOCAB = 512
IMG_DIM = 3 * IMG * IMG


class VQANet(nn.Module):
    def __init__(self, num_classes=30, emb=64, feat=256):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )

        self.embed = nn.Embedding(VOCAB, emb, padding_idx=0)
        self.qfc = nn.Sequential(nn.Linear(emb, emb), nn.ReLU(True))

        self.fuse = nn.Sequential(nn.Linear(128 + emb, feat), nn.ReLU(True))

        self.fc = nn.Linear(feat, num_classes)

    def _encode(self, x):
        b = x.shape[0]
        img = x[:, :IMG_DIM].view(b, 3, IMG, IMG)
        tok = x[:, IMG_DIM:].long().clamp_(0, VOCAB - 1)
        vfeat = self.cnn(img).view(b, -1)
        mask = (tok > 0).float().unsqueeze(-1)
        emb = self.embed(tok) * mask
        qfeat = self.qfc(emb.sum(1) / mask.sum(1).clamp_min(1.0))
        return self.fuse(torch.cat([vfeat, qfeat], dim=1))

    def forward(self, x):
        return self.fc(self._encode(x))


def split_vqanet(num_classes):
    import copy
    from flcore.trainmodel.models import BaseHeadSplit
    net = VQANet(num_classes=num_classes)
    head = copy.deepcopy(net.fc)
    net.fc = nn.Identity()
    return BaseHeadSplit(net, head)
