import torch.nn as nn
import timm

def get_model(num_classes=1, pretrained=True):
    """
    Returns an XceptionNet model with a binary classifier head.
    Outputs raw logits for BCEWithLogitsLoss.
    """
    # In timm, the classic Xception is 'xception'
    model = timm.create_model('xception', pretrained=pretrained, num_classes=num_classes)
    return model
