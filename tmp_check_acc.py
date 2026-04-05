import torch
import os

models_dir = r"d:\Repo\poly\models\detection"
for model in ["efficientnet_b4", "xception", "convnext_tiny"]:
    ckpt_path = os.path.join(models_dir, f"{model}_ckpt.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        acc = ckpt.get('best_val_acc', 'N/A')
        if isinstance(acc, float):
            print(f"{model}: {acc:.4f}")
        else:
            print(f"{model}: {acc}")
    else:
        print(f"{model}: Not found")
