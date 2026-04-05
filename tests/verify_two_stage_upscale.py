
import sys
import os
import unittest
from unittest.mock import MagicMock, patch

# Add repo root to path
sys.path.insert(0, os.getcwd())

# Mock realesrgan before importing ImageGenerator
mock_realesrgan = MagicMock()
sys.modules['realesrgan'] = mock_realesrgan
sys.modules['basicsr'] = MagicMock()
sys.modules['basicsr.archs.rrdbnet_arch'] = MagicMock()

from ml_modules.generation.generator import ImageGenerator
from PIL import Image
import io

def verify_upscale_pipeline():
    print("Verifying Two-Stage Upscale Pipeline (Unit Test Mode)...")
    
    # Configure Mock ESRGAN
    mock_upscaler_instance = MagicMock()
    mock_realesrgan.RealESRGANer.return_value = mock_upscaler_instance
    
    # Mock enhance to return a numpy array (dummy)
    def mock_enhance(img, outscale=None):
        print(f"MockESRGANer.enhance called with outscale={outscale}")
        return img, None
    mock_upscaler_instance.enhance.side_effect = mock_enhance

    gen = ImageGenerator()
    
    # Mock pipeline for generation to avoid loading real models
    mock_pipe = MagicMock()
    mock_pipe.return_value = MagicMock(images=[Image.new('RGB', (512, 512))])
    gen.pipelines["stabilityai/sdxl-turbo"] = mock_pipe
    
    # Run generation with upscale
    print("\n--- Testing generate() with upscale=True ---")
    gen.generate("test prompt", upscale=True)
    
    # Verification
    success = True
    
    # 1. Tiling parameters (passed to constructor)
    args, kwargs = mock_realesrgan.RealESRGANer.call_args
    if kwargs.get('tile') == 400 and kwargs.get('tile_pad') == 10:
        print("✓ Tiling parameters verified (tile=400, tile_pad=10)")
    else:
        print(f"✗ Tiling parameters incorrect: {kwargs}")
        success = False
    
    # 2. Two stages (calls to enhance)
    calls = mock_upscaler_instance.enhance.call_args_list
    outscales = [call.kwargs.get('outscale') for call in calls]
    if outscales == [2, 2]:
        print("✓ Two-stage upscale verified (2x then 2x)")
    else:
        print(f"✗ Upscale stages incorrect: {outscales}")
        success = False

    # Reset mocks for next test
    mock_upscaler_instance.enhance.reset_mock()
    mock_upscaler_instance.enhance.side_effect = mock_enhance
    
    print("\n--- Testing generate_image_from_image() with upscale=True ---")
    # Mock _load_img2img_pipeline to avoid loading real models
    gen._load_img2img_pipeline = MagicMock(return_value=True)
    gen._img2img_pipe = MagicMock()
    gen._img2img_pipe.return_value = MagicMock(images=[Image.new('RGB', (512, 512))])
    
    # Create dummy bytes
    dummy_img = Image.new('RGB', (512, 512))
    img_byte_arr = io.BytesIO()
    dummy_img.save(img_byte_arr, format='PNG')
    dummy_bytes = img_byte_arr.getvalue()
    
    gen.generate_image_from_image(dummy_bytes, "test prompt", upscale=True)
    
    calls = mock_upscaler_instance.enhance.call_args_list
    outscales = [call.kwargs.get('outscale') for call in calls]
    if outscales == [2, 2]:
        print("✓ Two-stage upscale verified for img2img (2x then 2x)")
    else:
        print(f"✗ Upscale stages incorrect for img2img: {outscales}")
        success = False

    if success:
        print("\nALL LOGIC VERIFICATIONS PASSED!")
    else:
        print("\nVERIFICATION FAILED!")
        sys.exit(1)

if __name__ == "__main__":
    verify_upscale_pipeline()
