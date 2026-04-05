
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import shutil
import os
import base64
import io
import sys
import time
import json
import asyncio
from ml_modules.generation.generator import ImageGenerator
from ml_modules.generation.video_processor import VideoProcessor

# Database import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from database.db import save_generated, get_all_generated, get_generation_count

router = APIRouter()

# Model Mapping
GENERATION_MODELS = {
    "fast": {"id": "stabilityai/sd-turbo", "label": "Fast (SD Turbo)"},
    "balanced": {"id": "stabilityai/sdxl-turbo", "label": "Balanced (SDXL Turbo)"},
    "quality": {"id": "runwayml/stable-diffusion-v1-5", "label": "High Quality (SD 1.5)"}
}

# Global instances
img_gen = None
vid_proc = None

@router.on_event("startup")
def startup_event():
    global img_gen
    img_gen = ImageGenerator()

def get_img_gen():
    global img_gen
    return img_gen

def get_vid_proc():
    global vid_proc
    if vid_proc is None:
        vid_proc = VideoProcessor()
    return vid_proc

@router.get("/models")
async def get_models():
    """Return available generation models."""
    return GENERATION_MODELS

@router.post("/generate/image")
async def generate_image(
    prompt: str = Form(...),
    model_key: str = Form("quality"),
    multi_gen: bool = Form(False),
    upscale: bool = Form(False),
    enhance_prompt: bool = Form(False),
    seed: int = Form(None),
    negative_prompt: str = Form(None)
):
    gen = get_img_gen()
    if not gen:
        return JSONResponse(content={"error": "Generator system not initialized"}, status_code=500)

    model_info = GENERATION_MODELS.get(model_key.lower())
    if not model_info:
        return JSONResponse(content={"error": f"Model '{model_key}' not found"}, status_code=400)
    
    model_id = model_info["id"]
    count = 3 if multi_gen else 1
    
    async def event_generator():
        results = []
        seeds = []
        
        for i in range(count):
            yield json.dumps({"type": "image_start", "index": i, "total": count}) + "\n"
            start_time = time.time()
            current_seed = seed + i if seed is not None else None
            
            # Queue to store callbacks from the sync generator
            queue = asyncio.Queue()

            def sync_preview_callback(data):
                # data: {"step": s, "total_steps": t, "preview": b64}
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "preview_step", 
                    "index": i, 
                    "data": data
                })

            def sync_upscale_callback(data):
                # data: {"stage": s, "total_stages": ts, "tile": t, "total_tiles": tt}
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "upscale_progress", 
                    "index": i, 
                    "data": data
                })

            loop = asyncio.get_event_loop()
            
            # Run generation in a threadpool since it's CPU/GPU intensive
            from fastapi.concurrency import run_in_threadpool
            
            gen_task = asyncio.create_task(run_in_threadpool(
                gen.generate,
                prompt, 
                model_id=model_id, 
                upscale=upscale, 
                enhance_prompt=enhance_prompt,
                seed=current_seed,
                negative_prompt=negative_prompt,
                preview_callback=sync_preview_callback,
                upscale_callback=sync_upscale_callback
            ))

            while not gen_task.done():
                try:
                    # Wait for a preview or task completion
                    while not queue.empty():
                        item = queue.get_nowait()
                        yield json.dumps(item) + "\n"
                    await asyncio.sleep(0.1)
                except Exception:
                    break
            
            gen_result = await gen_task

            if gen_result == "interrupted":
                yield json.dumps({"type": "interrupted"}) + "\n"
                return

            if gen_result is None:
                yield json.dumps({"type": "error", "message": "Image generation failed"}) + "\n"
                return

            image, final_seed = gen_result
            seeds.append(final_seed)

            # Convert to base64
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            img_bytes = buffered.getvalue()
            img_str = base64.b64encode(img_bytes).decode("utf-8")
            results.append(img_str)

            yield json.dumps({"type": "image_complete", "index": i, "image": img_str}) + "\n"

            # Save to database
            try:
                save_generated(
                    image_bytes=img_bytes,
                    prompt=prompt,
                    media_type="image",
                    ext=".png",
                    generation_time=time.time() - start_time
                )
            except Exception as e:
                print(f"DB save error: {e}")

            # Memory Cleanup
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        yield json.dumps({
            "type": "result",
            "images": results, 
            "multi": multi_gen, 
            "seeds": seeds
        }) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")

@router.post("/stop")
async def stop_generation():
    gen = get_img_gen()
    if gen:
        gen.stop()
        return {"status": "stopping"}
    return JSONResponse(content={"error": "Generator not active"}, status_code=500)


@router.post("/img2img")
async def generate_img2img(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    strength: float = Form(0.75),
    multi_gen: bool = Form(False),
    upscale: bool = Form(False),
    enhance_prompt: bool = Form(False),
    seed: int = Form(None),
    negative_prompt: str = Form(None)
):
    """Image-to-Image generation using ControlNet (Canny edges)."""
    gen = get_img_gen()
    if not gen:
        return JSONResponse(content={"error": "Generator system not initialized"}, status_code=500)

    if not prompt.strip():
        return JSONResponse(content={"error": "Prompt must not be empty"}, status_code=400)

    strength = max(0.1, min(1.0, strength))
    image_bytes = await image.read()
    count = 3 if multi_gen else 1
    
    from fastapi.concurrency import run_in_threadpool

    async def img2img_event_generator():
        results = []
        seeds = []
        
        for i in range(count):
            yield json.dumps({"type": "image_start", "index": i, "total": count}) + "\n"
            start_time = time.time()
            current_seed = seed + i if seed is not None else None
            
            queue = asyncio.Queue()

            def sync_preview_callback(data):
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "preview_step", 
                    "index": i, 
                    "data": data
                })

            def sync_upscale_callback(data):
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "upscale_progress", 
                    "index": i, 
                    "data": data
                })

            loop = asyncio.get_event_loop()
            
            gen_task = asyncio.create_task(run_in_threadpool(
                gen.generate_image_from_image, 
                image_bytes, 
                prompt, 
                strength,
                upscale=upscale,
                enhance_prompt=enhance_prompt,
                seed=current_seed,
                negative_prompt=negative_prompt,
                preview_callback=sync_preview_callback,
                upscale_callback=sync_upscale_callback
            ))

            while not gen_task.done():
                try:
                    while not queue.empty():
                        item = queue.get_nowait()
                        yield json.dumps(item) + "\n"
                    await asyncio.sleep(0.1)
                except Exception:
                    break
            
            image_data = await gen_task

            if image_data == "interrupted":
                yield json.dumps({"type": "interrupted"}) + "\n"
                return

            if not image_data or not isinstance(image_data, (tuple, list)):
                yield json.dumps({"type": "error", "message": "Img2Img generation failed"}) + "\n"
                return
            
            result, final_seed = image_data
            seeds.append(final_seed)

            # Convert to base64
            buffered = io.BytesIO()
            result.save(buffered, format="PNG")
            res_bytes = buffered.getvalue()
            img_str = base64.b64encode(res_bytes).decode("utf-8")
            results.append(img_str)

            yield json.dumps({"type": "image_complete", "index": i, "image": img_str}) + "\n"

            # Save to database
            try:
                save_generated(
                    image_bytes=res_bytes,
                    prompt=f"[img2img] {prompt}",
                    media_type="image",
                    ext=".png",
                    generation_time=time.time() - start_time
                )
            except Exception as e:
                print(f"DB img2img save error: {e}")

            # Memory Cleanup
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        yield json.dumps({
            "type": "result", "images": results, "multi": multi_gen, "seeds": seeds
        }) + "\n"

    return StreamingResponse(img2img_event_generator(), media_type="application/x-ndjson")


@router.post("/filter/video")
async def filter_video(file: UploadFile = File(...), filter_type: str = Form(...)):
    temp_path = f"temp_upload_{file.filename}"
    output_filename = f"processed_{os.path.splitext(file.filename)[0]}.webm"
    output_path = os.path.join("frontend/assets", output_filename)

    # Ensure assets folder exists
    os.makedirs("frontend/assets", exist_ok=True)

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    proc = get_vid_proc()
    try:
        proc.process_video(temp_path, output_path, filter_type=filter_type)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    # ── Save copy to generation_storage ──────────────────────────────────────
    try:
        if os.path.exists(output_path):
            with open(output_path, "rb") as vf:
                video_bytes = vf.read()
            ext = os.path.splitext(output_filename)[1] or ".webm"
            save_generated(
                image_bytes=video_bytes,
                prompt=f"filter:{filter_type} on {file.filename}",
                media_type="video",
                ext=ext
            )
    except Exception as e:
        print(f"DB video generation save error: {e}")

    return {"video_url": f"/static/assets/{output_filename}"}


@router.post("/inpaint")
async def generate_inpaint(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    prompt: str = Form(...),
    steps: int = Form(30),
    guidance_scale: float = Form(7.5),
    seed: int = Form(None),
    negative_prompt: str = Form(None),
    mask_blur: int = Form(5)
):
    gen = get_img_gen()
    if not gen:
        return JSONResponse(content={"error": "Generator system not initialized"}, status_code=500)

    image_bytes = await image.read()
    mask_bytes = await mask.read()
    
    from fastapi.concurrency import run_in_threadpool

    async def inpaint_event_generator():
        start_time = time.time()
        queue = asyncio.Queue()

        def sync_preview_callback(data):
            loop.call_soon_threadsafe(queue.put_nowait, {
                "type": "preview_step", 
                "index": 0, 
                "data": data
            })

        loop = asyncio.get_event_loop()
        
        gen_task = asyncio.create_task(run_in_threadpool(
            gen.generate_inpainting,
            image_bytes,
            mask_bytes,
            prompt,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            negative_prompt=negative_prompt,
            preview_callback=sync_preview_callback,
            mask_blur=mask_blur
        ))

        while not gen_task.done():
            try:
                while not queue.empty():
                    item = queue.get_nowait()
                    yield json.dumps(item) + "\n"
                await asyncio.sleep(0.1)
            except Exception:
                break
        
        gen_result = await gen_task

        if gen_result == "interrupted":
            yield json.dumps({"type": "interrupted"}) + "\n"
            return

        if not gen_result or not isinstance(gen_result, (tuple, list)):
            yield json.dumps({"type": "error", "message": "Inpainting failed"}) + "\n"
            return
        
        result, final_seed = gen_result

        # Convert to base64
        buffered = io.BytesIO()
        result.save(buffered, format="PNG")
        res_bytes = buffered.getvalue()
        img_str = base64.b64encode(res_bytes).decode("utf-8")

        yield json.dumps({"type": "image_complete", "index": 0, "image": img_str}) + "\n"

        # Save to database
        try:
            save_generated(
                image_bytes=res_bytes,
                prompt=f"[inpaint] {prompt}",
                media_type="image",
                ext=".png",
                generation_time=time.time() - start_time
            )
        except Exception as e:
            print(f"DB inpaint save error: {e}")

        # Final result message
        yield json.dumps({
            "type": "result", 
            "images": [img_str], 
            "multi": False, 
            "seeds": [final_seed]
        }) + "\n"

        # Memory Cleanup
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return StreamingResponse(inpaint_event_generator(), media_type="application/x-ndjson")


@router.get("/records")
async def get_generation_records():
    """Return all saved generated media from the database."""
    try:
        records = get_all_generated()
        return {"records": records, "count": len(records)}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@router.get("/records/count")
async def get_generation_count_api():
    try:
        return get_generation_count()
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
