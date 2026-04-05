import torch.nn as nn
import timm

def get_model(num_classes=1, pretrained=True):
    """
    Returns a ConvNeXt-Tiny model with a binary classifier head.
    Outputs raw logits for BCEWithLogitsLoss.
    """
    model = timm.create_model('convnext_tiny', pretrained=pretrained, num_classes=num_classes)
    return model
