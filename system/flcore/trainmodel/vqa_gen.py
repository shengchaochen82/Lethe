import torch.nn as nn

ASEQ = 3
AVOCAB = 256


class VQAGenNet(nn.Module):
    def __init__(self, aseq=ASEQ, avocab=AVOCAB):
        super().__init__()
        from flcore.trainmodel.vqa_net import VQANet
        enc = VQANet(num_classes=1)
        enc.fc = nn.Identity()
        self.base = enc
        self.head = nn.Linear(256, aseq * avocab)
        self.aseq, self.avocab = aseq, avocab

    def forward(self, x):
        ctx = self.base(x)
        return self.head(ctx).view(x.shape[0], self.aseq, self.avocab)
