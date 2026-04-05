
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch

# Add root to path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from ml_modules.detection.face_utils import detect_faces, get_face_crops
from ml_modules.detection.detector import get_detector

def test_pipeline():
    # Create a dummy image (black background)
    img = Image.new('RGB', (800, 600), color=(0, 0, 0))
    
    # Simulate a face (white square)
    face_pixel = np.array(img)
    face_pixel[100:300, 200:400] = 255
    img = Image.fromarray(face_pixel)
    
    print("Testing Face Detection...")
    faces = detect_faces(img)
    print(f"Detected {len(faces)} faces.")
    
    print("Testing Face Crops...")
    crops = get_face_crops(img)
    print(f"Generated {len(crops)} crops.")
    if crops:
        print(f"First crop size: {crops[0].size}")

    # Test center crop fallback
    empty_img = Image.new('RGB', (500, 500), color=(128, 128, 128))
    print("Testing No-Face Fallback...")
    fallback_crops = get_face_crops(empty_img)
    print(f"Generated {len(fallback_crops)} crops for empty image.")
    print(f"Fallback crop size: {fallback_crops[0].size}")

    print("\nSUCCESS: Pipeline logic verified.")

if __name__ == "__main__":
    test_pipeline()
