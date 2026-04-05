
import sys
import os

# Add repo root to path
sys.path.insert(0, os.getcwd())

from ml_modules.generation.generator import ImageGenerator

def test_prompt_enhancement():
    print("Testing Prompt Enhancement...")
    gen = ImageGenerator()
    user_prompt = "cat on a chair"
    enhanced, negative = gen.enhance_prompt(user_prompt)
    
    print(f"User Prompt: {user_prompt}")
    print(f"Enhanced: {enhanced}")
    print(f"Negative: {negative}")
    
    assert user_prompt in enhanced
    assert "masterpiece" in enhanced
    assert "blurry" in negative
    print("Prompt Enhancement test passed!")

def test_lcm_logic():
    print("\nTesting LCM Logic...")
    gen = ImageGenerator()
    # Mocking the pipeline object for logic check
    class MockPipe:
        def __init__(self):
            self.lora_loaded = False
        def load_lora_weights(self, weights):
            self.lora_loaded = True
            print(f"Mock: Loaded weights {weights}")
        def __call__(self, **kwargs):
            return type('obj', (object,), {'images': [Image.new('RGB', (512, 512))]})()

    from PIL import Image
    mock_pipe = MockPipe()
    model_id = "runwayml/stable-diffusion-v1-5"
    gen.pipelines[model_id] = mock_pipe
    
    # Test generation with LCM
    gen.generate("test", model_id=model_id, use_lcm=True)
    
    assert mock_pipe.lora_loaded == True
    assert gen._lcm_loaded[model_id] == True
    print("LCM Logic test passed!")

def test_upscale_logic():
    print("\nTesting Upscale Logic (Structure)...")
    gen = ImageGenerator()
    assert hasattr(gen, '_load_upscaler')
    assert hasattr(gen, 'generate')
    print("Upscale structure test passed!")

if __name__ == "__main__":
    test_prompt_enhancement()
    test_lcm_logic()
    test_upscale_logic()
    print("\nAll structural tests passed!")
