import os
import shutil
import sys
import cv2
from pathlib import Path

# Add root directory to sys.path to allow imports from ml_modules
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

try:
    from ml_modules.detection.face_utils import detect_face
    from PIL import Image
    import numpy as np
except ImportError as e:
    print(f"Error importing required modules: {e}")
    sys.exit(1)

# Configuration
SOURCE_DIR = root_dir / "database" / "archive (2)" / "content" / "fake_images"
REMOVED_DIR = root_dir / "database" / "archive (2)" / "removed_no_face"
LOG_DIR = root_dir / "logs"
LOG_FILE = LOG_DIR / "archive2_fake_face_filter.txt"
SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
PROGRESS_INTERVAL = 500

def filter_faces():
    # Ensure directories exist
    REMOVED_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Initialize counters
    total_scanned = 0
    images_kept = 0
    images_removed = 0

    # Get total count for progress estimation (optional)
    print("Scanning directory for total image count...")
    all_files = []
    for root, _, files in os.walk(SOURCE_DIR):
        for file in files:
            if Path(file).suffix.lower() in SUPPORTED_EXTENSIONS:
                all_files.append(os.path.join(root, file))
    
    total_to_process = len(all_files)
    print(f"Total images found: {total_to_process}")

    with open(LOG_FILE, 'w', encoding='utf-8') as log:
        log.write(f"Archive (2) Face Filtering Report\n")
        log.write(f"================================\n")
        log.write(f"Source: {SOURCE_DIR}\n")
        log.write(f"Removed to: {REMOVED_DIR}\n\n")

        for img_path_str in all_files:
            img_path = Path(img_path_str)
            total_scanned += 1

            try:
                # Load image
                # Using PIL to be consistent with face_utils.py expectations
                with Image.open(img_path) as img:
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    # Detect face
                    face_box = detect_face(img)
                
                if face_box is None:
                    # Move to removed folder
                    rel_path = img_path.relative_to(SOURCE_DIR)
                    dest_path = REMOVED_DIR / rel_path
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    # Close image before moving (though 'with' handles it)
                    shutil.move(str(img_path), str(dest_path))
                    images_removed += 1
                else:
                    images_kept += 1

            except Exception as e:
                log.write(f"ERROR processing {img_path}: {e}\n")
                print(f"Error processing {img_path}: {e}")

            # Progress Output
            if total_scanned % PROGRESS_INTERVAL == 0:
                print(f"Processed {total_scanned} / {total_to_process}")

        # Final Summary
        summary = (
            f"\nFinal Summary:\n"
            f"Total images scanned: {total_scanned}\n"
            f"Images kept (faces detected): {images_kept}\n"
            f"Images removed (no face): {images_removed}\n"
        )
        log.write(summary)
        print(summary)

if __name__ == "__main__":
    filter_faces()
