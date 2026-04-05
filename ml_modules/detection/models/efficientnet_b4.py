import torch.nn as nn
import timm

def get_model(num_classes=1, pretrained=True):
    """
    Returns an EfficientNet-B4 model with a binary classifier head.
    Outputs raw logits for BCEWithLogitsLoss.
    """
    model = timm.create_model('efficientnet_b4', pretrained=pretrained, num_classes=num_classes)
    return model
