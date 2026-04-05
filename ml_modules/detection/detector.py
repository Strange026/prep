import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from ml_modules.detection.face_utils import get_face_crops
from ml_modules.detection.ensemble_detector import EnsembleDetector
import os

class InferenceDetector:
    def __init__(self, device=None, threshold=0.5):
        # Determine device inside __init__ to avoid evaluation during import
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        self.threshold = threshold
        
        # Initialize Ensemble Detector
        # Default checkpoints dir is models/detection/
        self.ensemble = EnsembleDetector(device=self.device)

        # Preprocessing transform (same as ensemble)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    @property
    def model(self):
        """Expose the active model for Grad-CAM hook registration."""
        if hasattr(self, 'ensemble') and 'efficientnet_b4' in self.ensemble.models:
            return self.ensemble.models['efficientnet_b4']
        return None

    def preprocess_image(self, image):
        """
        Convert a numpy RGB image to a [1, 3, 224, 224] tensor for Grad-CAM.
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        tensor = self.transform(image).unsqueeze(0)
        device = torch.device(self.device)
        return tensor.to(device)

    def predict_image(self, image, use_face_crop=True, model_choice="ensemble"):
        """
        Runs the full inference pipeline: detect faces -> crop all -> ensemble predict each -> max result
        """
        if isinstance(image, np.ndarray):
            # Convert BGR (OpenCV) to RGB (PIL) if necessary
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        
        if use_face_crop:
            # STEP 3: Handle Multiple Faces
            crops = get_face_crops(image)
        else:
            crops = [image]
            
        results = []
        for crop in crops:
            res = self.ensemble.predict(crop, model_choice=model_choice)
            results.append(res)
            
        if not results:
            # Should not happen as get_face_crops has center-crop fallback
            return {"label": "Real", "fake_probability": 0.0, "confidence": 1.0, "scores_breakdown": {}}

        # Final prediction: fake_probability = max(probabilities)
        max_res = max(results, key=lambda r: r["fake_probability"])
        return max_res

    def process_video(self, video_path, frame_count=10, use_face_crop=True, model_choice="ensemble"):
        cap = cv2.VideoCapture(video_path)
        fake_probs = []
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0: 
            return {"label": "Real", "fake_probability": 0.0, "confidence": 0.0}
        
        step = max(1, total_frames // frame_count)
        
        count = 0
        extracted = 0
        res = {}
        while cap.isOpened() and extracted < frame_count:
            ret, frame = cap.read()
            if not ret: break
            
            if count % step == 0:
                # predict_image handles BGR to RGB
                res = self.predict_image(frame, use_face_crop=use_face_crop, model_choice=model_choice)
                fake_probs.append(res["fake_probability"])
                extracted += 1
            count += 1
            
        cap.release()
        
        if not fake_probs: 
            return {"label": "Real", "fake_probability": 0.0, "confidence": 1.0}
        
        # Simple averaging across frames
        avg_fake_prob = sum(fake_probs) / len(fake_probs)
        label = "Fake" if avg_fake_prob >= self.threshold else "Real"
        
        # Confidence calculation for video
        confidence = abs(avg_fake_prob - 0.5) * 2
        confidence = max(0, min(confidence, 1.0))

        return {
            "label": label,
            "fake_probability": round(avg_fake_prob, 4),
            "real_probability": round(1.0 - avg_fake_prob, 4),
            "confidence": round(confidence, 4),
            "scores_breakdown": res.get("scores_breakdown", {}) # Latest frame breakdown
        }

# Global singleton instance
_detector_instance = None

def get_detector():
    """Lazy loader for InferenceDetector singleton."""
    global _detector_instance
    if _detector_instance is None:
        print("Initializing deepfake ensemble detector...")
        _detector_instance = InferenceDetector()
        print("Deepfake ensemble detector ready.")
    return _detector_instance
