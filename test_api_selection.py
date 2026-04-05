
import requests
from pathlib import Path

def test_model_selection():
    url = "http://127.0.0.1:8000/api/detection/predict/image"
    # Create a dummy image
    img_path = Path("test_img.jpg")
    from PIL import Image
    Image.new('RGB', (224, 224), color=(255, 0, 0)).save(img_path)
    
    models = ["ensemble", "efficientnet_b4", "xception"]
    
    for model in models:
        print(f"\nTesting model type: {model}")
        with open(img_path, 'rb') as f:
            files = {'file': ('test_img.jpg', f, 'image/jpeg')}
            response = requests.post(f"{url}?model_type={model}", files=files)
            
        if response.status_code == 200:
            data = response.json()
            breakdown = data.get("breakdown", {})
            print(f"Status: SUCCESS")
            print(f"Breakdown: {breakdown}")
            
            if model == "efficientnet_b4":
                # neural_xc should be 0.0
                if breakdown.get("neural_xc") == 0.0:
                    print("Verification: Xception correctly skipped.")
                else:
                    print("Verification: FAILED (Xception not skipped)")
            elif model == "xception":
                if breakdown.get("neural_b4") == 0.0:
                    print("Verification: EfficientNet correctly skipped.")
                else:
                    print("Verification: FAILED (EfficientNet not skipped)")
        else:
            print(f"Status: FAILED ({response.status_code})")
            print(response.text)

    img_path.unlink()

if __name__ == "__main__":
    try:
        test_model_selection()
    except Exception as e:
        print(f"Error: {e}. Is the backend running?")
