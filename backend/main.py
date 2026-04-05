import os
# Prioritize local cache in D:\Repo but allow online fallback for sharing
os.environ["HF_HOME"] = r"D:\Repo\cache\huggingface"
os.environ["TRANSFORMERS_CACHE"] = r"D:\Repo\cache\huggingface"

import sys
from torchvision.transforms import functional as F

# Compatibility patch for BasicSR expecting deprecated torchvision module
sys.modules["torchvision.transforms.functional_tensor"] = F

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os

load_dotenv()
from backend.routers import detection, generation, stats

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models will load lazily on first use to save memory during server startup
    print("Server starting - models will be loaded on demand.", flush=True)
    
    yield

app = FastAPI(title="AI Synthetic Media & Deepfake Detection System", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/index.html")

app.include_router(detection.router, prefix="/api/detection", tags=["Detection"])
app.include_router(generation.router, prefix="/api/generation", tags=["Generation"])
app.include_router(stats.router, prefix="/api", tags=["Stats"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
