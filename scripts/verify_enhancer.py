
import sys
import os

# Add project root to sys.path
sys.path.insert(0, r"d:\Repo\poly")

from ml_modules.generation.generator import ImageGenerator

def test_enhancement():
    gen = ImageGenerator()
    
    # Test cases: model_id, prompt, enhance_prompt
    test_cases = [
        ("stabilityai/sdxl-turbo", "a majestic lion in the savanna", True),
        ("stabilityai/sd-turbo", "cyberpunk city at night", True),
        ("runwayml/stable-diffusion-v1-5", "cat wearing a suit", True),
        ("stabilityai/sdxl-turbo", "a majestic lion in the savanna", False),
    ]
    
    for model_id, prompt, enhance in test_cases:
        print(f"\n--- Testing Model: {model_id} | Enhance: {enhance} ---")
        
        # We can't easily run full generation without VRAM, 
        # but we can test the enhance_prompt logic directly
        if enhance:
            enhanced_p, enhanced_n = gen.enhance_prompt(prompt, model_id=model_id)
            print(f"Enhanced Prompt: {enhanced_p}")
            print(f"Enhanced Negative: {enhanced_n}")
        else:
            # Manually simulate the disabled path in generate()
            base_quality = "photorealistic, sharp focus, natural lighting, realistic textures"
            final_p = f"{prompt}, {base_quality}"
            base_negative = "painterly, stylization, blurry, low quality"
            print(f"Base Prompt: {final_p}")
            print(f"Base Negative: {base_negative}")

if __name__ == "__main__":
    test_enhancement()
