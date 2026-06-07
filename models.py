import torch.nn as nn
from torchvision.models import (
    ResNet18_Weights,
    EfficientNet_B0_Weights,
    MobileNet_V3_Small_Weights,
    resnet18,
    efficientnet_b0,
    mobilenet_v3_small,
)

from cnn_classifier import CNNClassifier

MODEL_NAMES = ("custom_cnn", "resnet18", "efficientnet_b0", "mobilenet_v3_small")

# Pretrained backbone'y trenowano na 224x224 — 400x400 drastycznie spowalnia forward pass.
MODEL_SETTINGS = {
    "custom_cnn": {"image_size": 400, "batch_size": 32},
    "resnet18": {"image_size": 224, "batch_size": 16},
    "efficientnet_b0": {"image_size": 224, "batch_size": 16},
    "mobilenet_v3_small": {"image_size": 224, "batch_size": 16},
}


def get_model_settings(name: str) -> dict:
    if name not in MODEL_SETTINGS:
        raise ValueError(f"Unknown model: {name}. Choose from {MODEL_NAMES}")
    return MODEL_SETTINGS[name]


def create_model(name: str) -> nn.Module:
    if name == "custom_cnn":
        return CNNClassifier()
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    if name == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 1)
        return model
    if name == "mobilenet_v3_small":
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, 1)
        return model
    raise ValueError(f"Unknown model: {name}. Choose from {MODEL_NAMES}")
