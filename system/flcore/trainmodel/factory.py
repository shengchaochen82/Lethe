import torch
import torchvision

from flcore.trainmodel.models import FedAvgCNN
from flcore.trainmodel.unet import UNet


def unet_in_channels(dataset):
    if any(k in dataset for k in ("ldctmayo", "ldct", "mayo", "ixisynth")):
        return 1
    if "reg" in dataset:
        return 2
    return 3


def build_model(args):
    model_str = args.model
    if model_str == "CNN":
        if "mnist" in args.dataset.lower():
            dim = 1024
        elif "Camelyon17" in args.dataset:
            dim = 1600
        else:
            dim = 10816
        args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=dim).to(args.device)

    elif model_str == "ResNet18":
        args.model = torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes).to(args.device)

    elif model_str == "ResNet18IN":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        m.fc = torch.nn.Linear(m.fc.in_features, args.num_classes)
        args.model = m.to(args.device)
        args.cache_tag = "_in"

    elif model_str == "UNet":
        args.model = UNet(in_ch=unet_in_channels(args.dataset), out_ch=1, c=32).to(args.device)

    elif model_str == "RegUNet":
        from flcore.trainmodel.reg_unet import RegUNet
        args.model = RegUNet(c=32).to(args.device)

    elif model_str == "CNN3D":
        from flcore.trainmodel.cnn3d import CNN3D
        args.model = CNN3D(in_ch=1, num_classes=args.num_classes, c=32).to(args.device)

    elif model_str == "VQANet":
        from flcore.trainmodel.vqa_net import VQANet
        args.model = VQANet(num_classes=args.num_classes).to(args.device)

    elif model_str == "VQANetVLM":
        from flcore.trainmodel.vqa_vlm import VQANetVLM
        args.model = VQANetVLM(num_classes=args.num_classes).to(args.device)

    elif model_str == "VQAGenNet":
        from flcore.trainmodel.vqa_gen import VQAGenNet
        args.model = VQAGenNet().to(args.device)

    elif model_str == "VQAGenVLM":
        from flcore.trainmodel.vqa_gen_vlm import VQAGenVLM
        args.model = VQAGenVLM().to(args.device)

    else:
        raise NotImplementedError
    return args.model
