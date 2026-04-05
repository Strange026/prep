import os
from dotenv import load_dotenv

load_dotenv()

envs = [
    'POLY_CACHE_DIR',
    'HF_HOME',
    'TORCH_HOME',
    'TRANSFORMERS_CACHE',
    'HF_HUB_CACHE'
]

print("--- Cache Environment Variables ---")
for env in envs:
    val = os.environ.get(env)
    print(f"{env}: {val}")
    if val:
        exists = os.path.exists(val)
        print(f"  Path exists: {exists}")
    else:
        print(f"  Warning: {env} is NOT set")

print("\n--- Summary ---")
if all(os.environ.get(env) and os.environ.get(env).startswith('D:') for env in envs):
    print("SUCCESS: All cache paths are directed to the D drive.")
else:
    print("FAILURE: Some cache paths are missing or not on the D drive.")
