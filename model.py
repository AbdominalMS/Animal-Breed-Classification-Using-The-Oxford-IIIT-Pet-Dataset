from torch import nn
from torchvision import models


NUM_CLASSES = 37

PRETRAINED_SPECS = {
    "convnext_small": (models.convnext_small, models.ConvNeXt_Small_Weights.DEFAULT),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT),
    "efficientnet_v2_s": (
        models.efficientnet_v2_s,
        models.EfficientNet_V2_S_Weights.DEFAULT,
    ),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
}


class PetCNN(nn.Module):
    """Original lightweight 2-layer CNN baseline kept for comparison."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, images):
        return self.classifier(self.features(images))


def get_preprocess_config(arch):
    """Return image normalization and resize settings matching pretrained weights."""
    if arch == "baseline":
        return {
            "image_size": 224,
            "resize_size": 256,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "interpolation": "bilinear",
        }
    if arch not in PRETRAINED_SPECS:
        raise ValueError(f"Unsupported architecture: {arch}")
    _, weights = PRETRAINED_SPECS[arch]
    t = weights.transforms()
    crop_size = t.crop_size[0] if isinstance(t.crop_size, (list, tuple)) else int(t.crop_size)
    resize_size = t.resize_size[0] if isinstance(t.resize_size, (list, tuple)) else int(t.resize_size)
    return {
        "image_size": crop_size,
        "resize_size": resize_size,
        "mean": list(t.mean),
        "std": list(t.std),
        "interpolation": t.interpolation.value,
    }


def _head_module(model, arch):
    if arch in ("convnext_small", "convnext_tiny"):
        return model.classifier[2]
    if arch == "efficientnet_v2_s":
        return model.classifier
    if arch == "resnet50":
        return model.fc
    return model.classifier


def build_model(arch="convnext_small", num_classes=NUM_CLASSES, pretrained=True, dropout=0.3):
    """Build either a pretrained transfer-learning model or the original PetCNN."""
    if arch == "baseline":
        return PetCNN(num_classes=num_classes)
    if arch not in PRETRAINED_SPECS:
        raise ValueError(f"Unsupported architecture: {arch}. Choose from {list(PRETRAINED_SPECS) + ['baseline']}")

    factory, weights = PRETRAINED_SPECS[arch]
    model = factory(weights=weights if pretrained else None)

    if arch in ("convnext_small", "convnext_tiny"):
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "efficientnet_v2_s":
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    return model


def set_backbone_trainable(model, arch, trainable):
    """Freeze or unfreeze backbone parameters while always keeping the head trainable."""
    head = _head_module(model, arch)
    head_ids = {id(p) for p in head.parameters()}
    for param in model.parameters():
        param.requires_grad = trainable or (id(param) in head_ids)


def split_param_groups(model, arch, backbone_lr, head_lr, weight_decay):
    """Create AdamW parameter groups with differential LRs and no decay on biases/norms."""
    head = _head_module(model, arch)
    head_ids = {id(p) for p in head.parameters()}

    groups = {
        "backbone_decay": [],
        "backbone_nodecay": [],
        "head_decay": [],
        "head_nodecay": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = id(param) in head_ids
        no_decay = param.ndim <= 1 or name.endswith(".bias")
        key = ("head_" if is_head else "backbone_") + ("nodecay" if no_decay else "decay")
        groups[key].append(param)

    param_groups = []
    for key, lr, wd in (
        ("backbone_decay", backbone_lr, weight_decay),
        ("backbone_nodecay", backbone_lr, 0.0),
        ("head_decay", head_lr, weight_decay),
        ("head_nodecay", head_lr, 0.0),
    ):
        if groups[key]:
            param_groups.append({"params": groups[key], "lr": lr, "weight_decay": wd})
    return param_groups
