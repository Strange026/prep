import cv2
import numpy as np
from PIL import Image
try:
    from facenet_pytorch import MTCNN
    import torch
    HAS_MTCNN = True
except ImportError:
    HAS_MTCNN = False

# Global detector instance to avoid re-init
_mtcnn = None

def get_mtcnn():
    global _mtcnn
    if HAS_MTCNN and _mtcnn is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        _mtcnn = MTCNN(keep_all=True, device=device, post_process=False, min_face_size=80)
    return _mtcnn

def detect_faces(image):
    """
    Detects all faces in an image using MTCNN with Haar fallback.
    Returns:
        list of dicts: [{'box': [x, y, x2, y2], 'score': float}]
    """
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image

    # 1. Try MTCNN
    detector = get_mtcnn()
    if detector:
        # MTCNN expects RGB PIL or numpy
        boxes, probs = detector.detect(image)
        if boxes is not None:
            results = []
            for box, prob in zip(boxes, probs):
                if prob > 0.9: # Confidence threshold
                    results.append({'box': box.tolist(), 'score': prob})
            if results: return results

    # 2. Fallback to Haar Cascade
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    
    if len(faces) > 0:
        return [{'box': [f[0], f[1], f[0]+f[2], f[1]+f[3]], 'score': 0.8} for f in faces]
    
    return []

def get_face_crops(image, margin=0.30):
    """
    Upgraded pipeline:
    - Detect multiple faces
    - Expand crops with margin
    - Filter small faces (<80px handled by MTCNN)
    - Fallback to center-crop if no face detected
    - Standardize to 224x224
    """
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    
    img_w, img_h = image.size
    face_data = detect_faces(image)
    
    crops = []
    
    if not face_data:
        # STEP 5: Fallback When No Face Detected -> Center Crop
        size = min(img_w, img_h)
        left = (img_w - size) // 2
        top = (img_h - size) // 2
        right = left + size
        bottom = top + size
        center_crop = image.crop((left, top, right, bottom)).resize((224, 224), Image.LANCZOS)
        return [center_crop]

    for face in face_data:
        x1, y1, x2, y2 = face['box']
        w = x2 - x1
        h = y2 - y1
        
        # STEP 2: Add Face Margin Expansion (30%)
        # For deepfake detection, we often need square crops or standardized ratios.
        # Let's expand equally in all directions.
        mx = w * margin
        my = h * margin
        
        ex1 = max(0, x1 - mx)
        ey1 = max(0, y1 - my)
        ex2 = min(img_w, x2 + mx)
        ey2 = min(img_h, y2 + my)
        
        # Crop and Resize
        crop = image.crop((ex1, ey1, ex2, ey2)).resize((224, 224), Image.LANCZOS)
        crops.append(crop)
        
    return crops

# Keep for compatibility if needed, but get_face_crops is preferred
def crop_face(image, margin=0.30):
    crops = get_face_crops(image, margin)
    return crops[0] if crops else image
