import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys
from pathlib import Path

# Add root to path
root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_dir))

from ml_modules.detection.models import efficientnet_b4, xception, convnext_tiny
from ml_modules.detection.model import get_model as get_legacy_model
from ml_modules.detection.refinements import AdvancedRefinements
import numpy as np

class EnsembleDetector:
    def __init__(self, checkpoints_dir=None, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if checkpoints_dir is None:
            checkpoints_dir = root_dir / "models" / "detection"
        else:
            checkpoints_dir = Path(checkpoints_dir)

        # Initialize Refinements
        self.refinements = AdvancedRefinements(device=self.device)

        # Model weights based on training performance
        self.weights = {
            "efficientnet_b4": 0.70,
            "xception": 0.30,
            "convnext_tiny": 0.0
        }

        # Initialize models once during initialization
        self.models = {}
        
        model_getters = {
            'efficientnet_b4': lambda: efficientnet_b4.get_model(num_classes=1, pretrained=False).to(self.device),
            'xception': lambda: xception.get_model(num_classes=1, pretrained=False).to(self.device),
            'convnext_tiny': lambda: convnext_tiny.get_model(num_classes=1, pretrained=False).to(self.device)
        }

        for name, getter in model_getters.items():
            print(f"Loading {name} model...", flush=True)
            model = getter()
            ckpt_path = checkpoints_dir / f"{name}.pth"
            if ckpt_path.exists():
                model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
                model.eval()
                print(f"Loaded {name} weights from {ckpt_path}")
            else:
                print(f"Warning: Checkpoint {ckpt_path} not found. Running with uninitialized weights.")
            self.models[name] = model

        # Inference transform
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, face_image, model_choice="ensemble"):
        """
        Predicts whether a face image is real or fake using a weighted ensemble
        or a specific selected model.
        Supports 5-crop inference.
        """
        if not isinstance(face_image, Image.Image):
            image_np = face_image
            face_image = Image.fromarray(face_image)
        else:
            image_np = np.array(face_image)

        # STEP 7: 5-Crop Inference
        resize = transforms.Resize(256)
        five_crop = transforms.FiveCrop(224)
        to_tensor = transforms.ToTensor()
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        resized_img = resize(face_image)
        crops = five_crop(resized_img)
        crop_tensors = torch.stack([normalize(to_tensor(crop)) for crop in crops]).to(self.device)
        
        with torch.no_grad():
            # Determine which models to run
            prob_b4 = 0.0
            prob_xc = 0.0
            
            if model_choice in ["ensemble", "efficientnet_b4"]:
                out_b4 = self.models['efficientnet_b4'](crop_tensors)
                prob_b4 = torch.sigmoid(out_b4).mean().item()
                
            if model_choice in ["ensemble", "xception"]:
                out_xc = self.models['xception'](crop_tensors)
                prob_xc = torch.sigmoid(out_xc).mean().item()

        # Dynamic Weights based on choice
        weights = self.weights.copy()
        if model_choice == "efficientnet_b4":
            weights = {"efficientnet_b4": 1.0, "xception": 0.0, "convnext_tiny": 0.0}
        elif model_choice == "xception":
            weights = {"efficientnet_b4": 0.0, "xception": 1.0, "convnext_tiny": 0.0}

        # Neural Ensemble
        neural_score = (
            (prob_b4 * weights['efficientnet_b4']) +
            (prob_xc * weights['xception'])
        )

        # Signal Refinements
        fft_score = self.refinements.calculate_fft_score(image_np)
        prnu_score = self.refinements.extract_noise_residual(image_np)

        # Combine
        # When specific model is chosen, we still provide signal processing as secondary validator
        # but keep it consistent with the user's focus.
        final_fake_probability = (0.85 * neural_score) + (0.075 * fft_score) + (0.075 * prnu_score)

        label = "Fake" if final_fake_probability >= 0.5 else "Real"
        confidence = max(0, min(abs(final_fake_probability - 0.5) * 2, 1.0))

        return {
            "label": label,
            "fake_probability": round(final_fake_probability, 4),
            "real_probability": round(1.0 - final_fake_probability, 4),
            "confidence": round(confidence, 4),
            "scores_breakdown": {
                "neural_b4": round(float(prob_b4), 4),
                "neural_xc": round(float(prob_xc), 4),
                "fft_score": round(float(fft_score), 4),
                "prnu_score": round(float(prnu_score), 4)
            }
        }
