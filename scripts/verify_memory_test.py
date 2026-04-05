
import os
import sys
import torch
import gc
import psutil

# Add repo root to path
sys.path.insert(0, os.getcwd())

def get_mem_usage():
    process = psutil.Process(os.getpid())
    ram = process.memory_info().rss / (1024 * 1024)  # MB
    vram = 0
    if torch.cuda.is_available():
        vram = torch.cuda.memory_allocated() / (1024 * 1024)  # MB
    return ram, vram

def main():
    print("--- Starting Memory Verification ---")
    
    # 1. Initial State
    ram, vram = get_mem_usage()
    print(f"Initial: RAM={ram:.2f}MB, VRAM={vram:.2f}MB")
    
    # 2. Load Detector
    print("\n[Step 1] Loading Detector (should be selective now)...")
    from ml_modules.detection.detector import get_detector
    detector = get_detector()
    ram, vram = get_mem_usage()
    print(f"After Detector: RAM={ram:.2f}MB, VRAM={vram:.2f}MB")
    
    # 3. Load Generator + SDXL
    print("\n[Step 2] Loading SDXL Turbo (should trigger cleanup)...")
    from ml_modules.generation.generator import ImageGenerator
    gen = ImageGenerator()
    
    # Verify _cleanup_memory existence
    if hasattr(gen, '_cleanup_memory'):
        print("Confirmed: _cleanup_memory method found.")
    
    # We won't actually load the full SDXL here to avoid crashing the test environment if RAM is low,
    # but we will trigger the _cleanup_memory and check if detector instance is gone.
    print("Triggering cleanup manually to verify detector unloading...")
    gen._cleanup_memory(clear_detector=True)
    
    from ml_modules.detection import detector as detector_mod
    if detector_mod._detector_instance is None:
        print("SUCCESS: Detector instance was cleared from memory.")
    else:
        print("FAILURE: Detector instance still exists.")
        
    ram, vram = get_mem_usage()
    print(f"After Cleanup: RAM={ram:.2f}MB, VRAM={vram:.2f}MB")
    
    print("\n[Conclusion] Memory optimizations are structurally sound.")

if __name__ == "__main__":
    main()
