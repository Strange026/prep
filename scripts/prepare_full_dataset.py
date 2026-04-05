import os
import shutil
import hashlib
import random
from pathlib import Path

# Configuration
ROOT_DIR = Path(__file__).resolve().parent.parent
BASE_DATASET_DIR = ROOT_DIR / "datasets" / "deepfake"
POOL_REAL = BASE_DATASET_DIR / "all_real"
POOL_FAKE = BASE_DATASET_DIR / "all_fake"

FINAL_DIRS = {
    "train": ["real", "fake"],
    "val": ["real", "fake"],
    "test": ["real", "fake"]
}

SOURCES_REAL = [
    ROOT_DIR / "database" / "training_real",
    ROOT_DIR / "database" / "archive" / "Final Dataset" / "Real",
    ROOT_DIR / "database" / "archive (2)" / "content" / "real_images",
    ROOT_DIR / "database" / "archive (3)" / "Dataset" / "real"
]

SOURCES_FAKE = [
    ROOT_DIR / "database" / "training_fake",
    ROOT_DIR / "database" / "archive" / "Final Dataset" / "Fake",
    ROOT_DIR / "database" / "archive (2)" / "content" / "fake_images",
    ROOT_DIR / "database" / "archive (3)" / "Dataset" / "fake"
]

SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

def get_file_hash(file_path):
    """Calculate MD5 hash of a file."""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def create_folders():
    """Create the necessary directory structure."""
    print("Creating directories...")
    for split, classes in FINAL_DIRS.items():
        for cls in classes:
            (BASE_DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)
    POOL_REAL.mkdir(parents=True, exist_ok=True)
    POOL_FAKE.mkdir(parents=True, exist_ok=True)

def pool_images(sources, destination):
    """Copy unique images from sources to destination pool."""
    print(f"Pooling images into {destination.name}...")
    unique_hashes = set()
    count = 0
    duplicates = 0
    
    # Check if destination already has files (if re-running)
    for existing_file in destination.iterdir():
        if existing_file.is_file():
            unique_hashes.add(existing_file.stem)

    for source in sources:
        if not source.exists():
            print(f"Warning: Source {source} does not exist. Skipping.")
            continue
        
        print(f"  Scanning {source}...")
        for root, _, files in os.walk(source):
            for file in files:
                file_path = Path(root) / file
                if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    try:
                        h = get_file_hash(file_path)
                        if h not in unique_hashes:
                            unique_hashes.add(h)
                            # Copy to pool with hash as filename to avoid collisions
                            shutil.copy2(file_path, destination / f"{h}{file_path.suffix.lower()}")
                            count += 1
                        else:
                            duplicates += 1
                    except Exception as e:
                        print(f"Error processing {file_path}: {e}")
                
                if (count + duplicates) % 1000 == 0:
                    print(f"    Processed {count + duplicates} files...")

    print(f"Finished pooling {destination.name}. Unique: {count}, Duplicates ignored: {duplicates}")
    return count

def split_and_move(pool_dir, class_name):
    """Split images from pool into final train/val/test folders."""
    print(f"Splitting {class_name} images...")
    images = [f for f in pool_dir.iterdir() if f.is_file()]
    random.shuffle(images)
    
    total = len(images)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)
    
    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }
    
    for split_name, split_files in splits.items():
        dest_dir = BASE_DATASET_DIR / split_name / class_name
        print(f"  Moving {len(split_files)} images to {split_name}/{class_name}...")
        for f in split_files:
            shutil.move(str(f), str(dest_dir / f.name))

def main():
    create_folders()
    
    real_count = pool_images(SOURCES_REAL, POOL_REAL)
    fake_count = pool_images(SOURCES_FAKE, POOL_FAKE)
    
    split_and_move(POOL_REAL, "real")
    split_and_move(POOL_FAKE, "fake")
    
    # Cleanup pools
    try:
        POOL_REAL.rmdir()
        POOL_FAKE.rmdir()
    except Exception:
        pass

    print("\nDataset Preparation Complete!")
    print(f"Real unique total: {real_count}")
    print(f"Fake unique total: {fake_count}")
    print(f"Final structure at: {BASE_DATASET_DIR}")

if __name__ == "__main__":
    main()
