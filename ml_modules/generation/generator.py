import sys
import os

# Set HuggingFace cache to D: drive before other imports
os.environ["HF_HOME"] = r"D:\Repo\cache\huggingface"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"D:\Repo\cache\huggingface\hub"

from torchvision.transforms import functional as F

# Compatibility patch for BasicSR expecting deprecated torchvision module
sys.modules["torchvision.transforms.functional_tensor"] = F

import torch
import base64
from diffusers import (
    AutoPipelineForText2Image, 
    StableDiffusionControlNetImg2ImgPipeline, 
    StableDiffusionInpaintPipeline,
    ControlNetModel,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
    AutoencoderKL,
    EulerDiscreteScheduler
)
from transformers import (
    CLIPTextModel, 
    CLIPTextModelWithProjection, 
    CLIPTokenizer
)
import traceback
import gc
import io
import numpy as np
import cv2
from PIL import Image
# os already imported at top
import requests
import random
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet


class InterruptedError(Exception):
    pass


class ImageGenerator:
    def __init__(self):
        self.pipelines = {}          # Cache for text-to-image models: { model_id: pipe }
        self.current_model = None
        self._interrupt = False

        # ── ControlNet / Img2Img pipeline (loaded once, reused) ──────────────
        self._controlnet = None
        self._img2img_pipe = None

        # ── AI Upscaler (loaded once, reused) ────────────────────────────────
        self._upscaler = None
        # ── Inpainting pipeline (loaded lazily) ────────────────────────────────
        self._inpaint_pipe = None
        self._lcm_loaded = {} # Track which pipelines have LCM LoRA loaded

    # ─────────────────────────────────────────────────────────────────────────
    # Stop helper (shared by both pipelines)
    # ─────────────────────────────────────────────────────────────────────────
    def stop(self):
        print("Stopping generation...", flush=True)
        self._interrupt = True

    # ─────────────────────────────────────────────────────────────────────────
    # Text-to-Image pipeline loader (unchanged)
    # ─────────────────────────────────────────────────────────────────────────
    def _load_upscaler(self):
        if self._upscaler is not None:
            return True

        print("Loading RealESRGAN_x4plus upscaler...", flush=True)
        try:
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            model_path = os.path.join(os.getcwd(), "models", "RealESRGAN_x4plus.pth")
            
            if not os.path.exists(model_path):
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
                print(f"Downloading RealESRGAN model from {url}...", flush=True)
                response = requests.get(url, stream=True)
                with open(model_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)

            self._upscaler = RealESRGANer(
                scale=4,
                model_path=model_path,
                model=model,
                tile=400,
                tile_pad=10,
                pre_pad=0,
                half=torch.cuda.is_available()
            )
            print("Upscaler ready.", flush=True)
            return True
        except Exception as e:
            print(f"Error loading upscaler: {e}", flush=True)
            traceback.print_exc()
            return False

    def enhance_prompt(self, user_prompt, model_id=None):
        """
        Structure: SUBJECT + ENVIRONMENT + MATERIALS + LIGHTING + CAMERA + QUALITY.
        Applies model-specific strategy for better realism and artifact suppression.
        """
        model_id = (model_id or "").lower()
        is_sdxl = "sdxl" in model_id
        is_sdturbo = "sd-turbo" in model_id
        
        # 1. Subject & Intent Extraction (Preserve User Input)
        subject = user_prompt.strip()
        
        # 2. Model-Specific Strategies
        if is_sdxl:
            # High-signal tokens for SDXL Turbo (low-step optimization)
            materials = "realistic textures, physically accurate materials"
            lighting = "natural lighting, global illumination"
            camera = "cinematic photography, sharp focus"
            quality = "8k uhd, photorealistic, stable geometry"
            neg_artifacts = "painterly textures, stylization, illustration, brush strokes, warped geometry, melted surfaces, plastic textures"
        elif is_sdturbo:
            # Quality anchors for SD Turbo
            materials = "detailed surfaces"
            lighting = "soft shadows, realistic light"
            camera = "macro photography"
            quality = "masterpiece, high-signal detail"
            neg_artifacts = "blurry, low quality, noise, grain, stylized"
        else:
            # Defaults for SD 1.5 or others
            materials = "highly detailed"
            lighting = "studio lighting"
            camera = "professional photo"
            quality = "masterpiece, highly detailed"
            neg_artifacts = "cartoon, anime, digital art, logo, watermark"

        # 3. Structure the prompt (SUBJECT + ENVIRONMENT + MATERIALS + LIGHTING + CAMERA + QUALITY)
        # Environment is often contextual to the subject, so we add a generic realistic anchor
        environment = "natural setting"
        
        structured_tokens = [
            subject,
            environment,
            materials,
            lighting,
            camera,
             quality
        ]
        
        # Filter and compress (Token Efficiency 25-45 tokens approx)
        enhanced_prompt = ", ".join([t for t in structured_tokens if t])
        
        # 4. Negative Prompt Artifact Prevention
        base_neg = "(worst quality, low quality:1.4), blurry, bad anatomy, extra fingers, missing fingers, cropped, watermark, text, signature"
        enhanced_negative = f"{base_neg}, {neg_artifacts}"
        
        return enhanced_prompt, enhanced_negative

    def _cleanup_memory(self, clear_detector=True):
        """Aggressively free up RAM and VRAM."""
        print("Starting aggressive memory cleanup...", flush=True)
        
        # 1. Clear internal pipeline cache
        if hasattr(self, 'pipelines'):
            self.pipelines.clear()
        
        # 2. Clear other heavy components if not in use
        self._upscaler = None
        self._img2img_pipe = None
        self._controlnet = None
        self._lcm_loaded = {}
        
        # 3. Clear the global deepfake detector if requested
        if clear_detector:
            try:
                from ml_modules.detection import detector
                if hasattr(detector, '_detector_instance') and detector._detector_instance is not None:
                    print("Unloading deepfake detector to free RAM...", flush=True)
                    # Delete internal components to be absolutely sure
                    inst = detector._detector_instance
                    if hasattr(inst, 'ensemble'):
                        if hasattr(inst.ensemble, 'models'):
                            inst.ensemble.models = {}
                        if hasattr(inst.ensemble, 'legacy_model'):
                            inst.ensemble.legacy_model = None
                    detector._detector_instance = None
            except Exception as e:
                print(f"Warning during detector cleanup: {e}")

        # 4. Force garbage collection and CUDA cache clear multiple times for thoroughness
        for _ in range(3):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        print("Memory cleanup complete.", flush=True)

    def _resolve_path(self, model_id):
        """Intelligently resolve model_id to a local snapshot if available, else return original."""
        try:
            # Handle standard model IDs like "stabilityai/sdxl-turbo"
            safe_name = f"models--{model_id.replace('/', '--')}"
            hub_path = os.path.join(r"D:\Repo\cache\huggingface\hub", safe_name)
            
            if os.path.exists(hub_path):
                # Try to find the latest snapshot from refs/main
                ref_path = os.path.join(hub_path, "refs", "main")
                snapshot_hash = None
                if os.path.exists(ref_path):
                    with open(ref_path, "r") as f:
                        snapshot_hash = f.read().strip()
                
                # If no ref/main, just take the first folder in snapshots
                if not snapshot_hash:
                    snapshot_dir = os.path.join(hub_path, "snapshots")
                    if os.path.exists(snapshot_dir):
                        dirs = os.listdir(snapshot_dir)
                        if dirs:
                            snapshot_hash = dirs[0]
                
                if snapshot_hash:
                    local_path = os.path.join(hub_path, "snapshots", snapshot_hash)
                    # VERIFY: Ensure it's a valid model directory by checking for index/config AND essential components
                    if os.path.exists(local_path):
                        has_index = os.path.exists(os.path.join(local_path, "model_index.json")) or \
                                   os.path.exists(os.path.join(local_path, "config.json"))
                        
                        # Check for essential pipeline subfolders
                        essential_subfolders = ["tokenizer", "unet", "vae", "text_encoder"]
                        has_essentials = all(os.path.isdir(os.path.join(local_path, f)) for f in essential_subfolders)

                        if has_index and has_essentials:
                            print(f"Locator: Found complete local snapshot for {model_id} -> {local_path}", flush=True)
                            return local_path
                        else:
                            print(f"Locator: Found snapshot dir for {model_id} but it is incomplete (missing components/config). Falling back.", flush=True)
        except Exception as e:
            print(f"Locator Warning: Failed to resolve local path for {model_id}: {e}")
            
        return model_id

    def _get_safe_resolution(self, target_h=512, target_w=512):
        """
        Dynamically determine if it's safe to use a higher resolution (e.g., 640x640)
        based on available VRAM. Default to 512x512 for stability on 4GB cards.
        """
        if not torch.cuda.is_available():
            return 512, 512
            
        try:
            free_vram, total_vram = torch.cuda.mem_get_info()
            free_gb = free_vram / (1024**3)
            
            # If we have > 1.5GB free before generation starts, we can risk 640x640
            # Note: This is a heuristic for 4GB cards.
            if free_gb > 1.5:
                print(f"Safe Resolution Detection: {free_gb:.2f}GB free VRAM. Allowing 640x640.", flush=True)
                return 640, 640
        except Exception as e:
            print(f"Resolution Detection Warning: {e}")
            
        return 512, 512

    def _load_model(self, model_id):
        # Aggressively cleanup before loading a new heavy model
        self._cleanup_memory(clear_detector=True)
        
        # Intelligent path resolution
        orig_model_id = model_id
        model_id = self._resolve_path(model_id)
        
        print(f"Loading pipeline components: {orig_model_id}...", flush=True)
        try:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            # Optimization for SDXL Turbo
            is_sdxl = "sdxl" in model_id.lower()
            
            if is_sdxl:
                print("1/6 Loading Tokenizers...", flush=True)
                tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
                tokenizer_2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")
                
                print("2/6 Loading Text Encoders...", flush=True)
                text_encoder = CLIPTextModel.from_pretrained(
                    model_id, 
                    subfolder="text_encoder", 
                    torch_dtype=dtype, 
                    use_safetensors=True,
                    variant="fp16",
                    low_cpu_mem_usage=True,
                    device_map=None
                )
                if torch.cuda.is_available():
                    # Move to GPU immediately to free up CPU RAM for the heavy UNet
                    text_encoder.to("cuda")
                
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
                text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
                    model_id, 
                    subfolder="text_encoder_2", 
                    torch_dtype=dtype, 
                    use_safetensors=True,
                    variant="fp16",
                    low_cpu_mem_usage=True,
                    device_map=None
                )
                if torch.cuda.is_available():
                    text_encoder_2.to("cuda")

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                print("3/6 Loading UNet...", flush=True)
                unet = UNet2DConditionModel.from_pretrained(
                    model_id, 
                    subfolder="unet", 
                    torch_dtype=dtype, 
                    use_safetensors=True,
                    variant="fp16",
                    low_cpu_mem_usage=True,
                    device_map=None
                )
                # DO NOT move UNet to CUDA yet, it's 5GB and might not fit in 4GB VRAM
                
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                print("4/6 Loading VAE...", flush=True)
                vae = AutoencoderKL.from_pretrained(
                    model_id, 
                    subfolder="vae", 
                    torch_dtype=dtype, 
                    use_safetensors=True,
                    variant="fp16",
                    low_cpu_mem_usage=True,
                    device_map=None
                )
                if torch.cuda.is_available():
                    vae.to("cuda")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                print("5/6 Assembling Pipeline...", flush=True)
                pipe = StableDiffusionXLPipeline(
                    vae=vae,
                    text_encoder=text_encoder,
                    text_encoder_2=text_encoder_2,
                    tokenizer=tokenizer,
                    tokenizer_2=tokenizer_2,
                    unet=unet,
                    scheduler=EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler"),
                    force_zeros_for_empty_prompt=True,
                    add_watermarker=False
                )

            else:
                # Fallback for simpler models (e.g., SD 1.5, SD Turbo)
                is_sd15 = "stable-diffusion-v1-5" in orig_model_id.lower() or "stable-diffusion-v1-5" in str(model_id).lower()
                is_sdturbo = "sd-turbo" in orig_model_id.lower() or "sd-turbo" in str(model_id).lower()

                kwargs = {
                    "torch_dtype": dtype,
                    "use_safetensors": True,
                    "low_cpu_mem_usage": True
                }
                # Many models ship a dedicated fp16 variant, but some SD 1.5 / SD Turbo
                # snapshots do not. Only request the fp16 variant when we are confident
                # it exists to avoid the "variant=fp16" error.
                if torch.cuda.is_available() and not (is_sd15 or is_sdturbo):
                    kwargs["variant"] = "fp16"
                
                pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)

            # Step 4: Memory Optimization
            print("6/6 Applying Optimizations...", flush=True)
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()

            if torch.cuda.is_available():
                # Step 4: Enable sequential cpu offload for small GPUs
                pipe.enable_sequential_cpu_offload()

            # VAE Verification
            print(f"VAE Verification: {type(pipe.vae).__name__} loaded.", flush=True)
            if is_sdxl and not isinstance(pipe.vae, AutoencoderKL):
                 print("WARNING: Unexpected VAE type for SDXL. Potential color/texture issues.", flush=True)

            print("Pipeline ready.", flush=True)
            return pipe
        except Exception as e:
            print(f"CRITICAL Error during model loading for {model_id}: {e}", flush=True)
            traceback.print_exc()
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # ControlNet + Img2Img pipeline loader (called lazily, once)
    # ─────────────────────────────────────────────────────────────────────────
    def _load_img2img_pipeline(self):
        if self._img2img_pipe is not None:
            return True  # Already loaded

        # CRITICAL: Clear existing pipelines to free RAM before loading a new heavy one
        if len(self.pipelines) > 0:
            print("Cleaning up text-to-image models to free RAM for img2img...", flush=True)
            self.pipelines.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print("Loading ControlNet (canny) model...", flush=True)
        try:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32

            # Optimization for ControlNet loading
            cn_kwargs = {
                "torch_dtype": dtype,
                "use_safetensors": True
            }

            self._controlnet = ControlNetModel.from_pretrained(
                "lllyasviel/sd-controlnet-canny",
                low_cpu_mem_usage=True,
                **cn_kwargs
            )

            print("Loading StableDiffusionControlNetImg2ImgPipeline...", flush=True)
            
            # Optimized pipeline loading
            pipe_kwargs = {
                "controlnet": self._controlnet,
                "torch_dtype": dtype,
                "safety_checker": None,
                "low_cpu_mem_usage": True,
                "use_safetensors": True
            }
            
            # Some SD 1.5 checkpoints do not ship a dedicated fp16 variant.
            # For this specific model we avoid passing `variant="fp16"` to
            # prevent the same error seen in text-to-image loading.
            if torch.cuda.is_available():
                pipe_kwargs["device_map"] = "balanced"

            self._img2img_pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                **pipe_kwargs
            )

            if self._img2img_pipe:
                self._img2img_pipe.enable_attention_slicing()
                self._img2img_pipe.enable_vae_slicing()

                if torch.cuda.is_available():
                    # Sequential offload is safer for low VRAM
                    self._img2img_pipe.enable_sequential_cpu_offload()

            print("Img2Img pipeline ready.", flush=True)
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load img2img pipeline: {e}", flush=True)
            traceback.print_exc()
            self._controlnet = None
            self._img2img_pipe = None
            return False

    def _decode_latents_to_base64(self, latents, pipe):
        """Decode intermediate latents to a base64 string for preview with VRAM safety."""
        try:
            # VRAM safety check: don't attempt if free VRAM is too low (< 500MB)
            if torch.cuda.is_available():
                free_vram, _ = torch.cuda.mem_get_info()
                if free_vram < 500 * 1024**2:
                    # Log once or silently skip
                    return None

            with torch.no_grad():
                # Scale latents (model specific factor 0.18215 for SD 1.5/Turbo, 0.13025 for SDXL)
                is_sdxl = isinstance(pipe, StableDiffusionXLPipeline)
                scaling_factor = 0.13025 if is_sdxl else 0.18215
                
                # Move to CPU for processing to avoid VRAM accumulation
                latents_cpu = latents.detach().cpu()
                
                # We need to move it back to VAE device for decoding, but ensure we don't leak
                latents_dec = latents_cpu.to(pipe.vae.device, dtype=pipe.vae.dtype) / scaling_factor
                
                image = pipe.vae.decode(latents_dec).sample[0]
                image = (image / 2 + 0.5).clamp(0, 1)
                
                # Immediately move back to CPU
                image = image.cpu().permute(1, 2, 0).float().numpy()
                image = (image * 255).round().astype("uint8")
                
                pil_img = Image.fromarray(image)
                buffered = io.BytesIO()
                pil_img.save(buffered, format="JPEG", quality=70) # Lower quality for faster transfer
                return base64.b64encode(buffered.getvalue()).decode("utf-8")
        except Exception as e:
            print(f"Preview decoding failed: {e}", flush=True)
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # Canny edge extractor
    # ─────────────────────────────────────────────────────────────────────────
    def _extract_canny_edges(self, pil_image):
        """Convert PIL image → Canny edge map as PIL image (RGB)."""
        if self._interrupt:
            raise InterruptedError("Generation stopped by user.")
        np_img = np.array(pil_image.convert("RGB"))
        gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        # ControlNet expects RGB – replicate the single channel to 3 channels
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(edges_rgb)

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Text-to-Image generation
    # ─────────────────────────────────────────────────────────────────────────
    def generate(self, prompt, model_id="stabilityai/sdxl-turbo", height=512, width=512, steps=None, guidance_scale=None, upscale=False, use_lcm=False, enhance_prompt=False, seed=None, negative_prompt=None, preview_callback=None, upscale_callback=None):
        """
        Generate an image using the specified model.
        """
        print("Generating image...", flush=True)
        self._interrupt = False

        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

        if enhance_prompt:
            enhanced_p, enhanced_n = self.enhance_prompt(prompt, model_id=model_id)
            prompt = enhanced_p
            negative_prompt = (negative_prompt + ", " + enhanced_n) if negative_prompt else enhanced_n
        else:
            # Minimal "safe realism anchors" even when disabled
            base_quality = "photorealistic, sharp focus, natural lighting, realistic textures"
            prompt = f"{prompt}, {base_quality}"
            base_negative = "painterly, stylization, blurry, low quality"
            negative_prompt = (negative_prompt + ", " + base_negative) if negative_prompt else base_negative

        # The pipeline must be created once and reused for every generation request.
        if model_id not in self.pipelines:
            if len(self.pipelines) > 0:
                print("Cleaning up old models to free RAM...", flush=True)
                self.pipelines.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if self._interrupt:
                return "interrupted"

            pipe = self._load_model(model_id)
            if pipe:
                self.pipelines[model_id] = pipe
            else:
                return None

        pipe = self.pipelines[model_id]

        # Model-Specific Parameter Defaults: laptop-friendly
        is_sd15 = "stable-diffusion-v1-5" in model_id

        if use_lcm and is_sd15:
            if model_id not in self._lcm_loaded:
                print("Loading LCM LoRA for SD 1.5...", flush=True)
                pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
                self._lcm_loaded[model_id] = True
            steps = 4
            guidance_scale = 1.0
        else:
            if steps is None:
                # Optimized for SDXL Turbo: 6-8 steps range (target 7)
                steps = 25 if is_sd15 else 7   
            if guidance_scale is None:
                # Optimized for SDXL Turbo: 1.0-1.5 range (target 1.2)
                guidance_scale = 7.5 if is_sd15 else 1.2  

        # Dynamic Resolution Management
        height, width = self._get_safe_resolution()

        def interrupt_callback(pipe_local, step_index, timestep, callback_kwargs):
            if self._interrupt:
                print(f"Interrupted at step {step_index}", flush=True)
                raise InterruptedError("Generation stopped by user.")
            
            # Send progressive preview
            if preview_callback:
                latents = callback_kwargs.get("latents")
                if latents is not None:
                    # Decode only every N steps if needed, but for SDXL (7 steps) we show all
                    b64_preview = self._decode_latents_to_base64(latents, pipe_local)
                    preview_callback({
                        "step": step_index + 1,
                        "total_steps": steps,
                        "preview": b64_preview
                    })
            
            return callback_kwargs

        try:
            # Step 6: Safe Generation Wrapper
            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                generator=generator,
                callback_on_step_end=interrupt_callback
            )
            image = result.images[0]
            
            if upscale:
                if self._load_upscaler():
                    print("Upscaling image with RealESRGAN...", flush=True)
                    img_np = np.array(image)
                    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    
                    # Estimate tiles (RealESRGANer default tile size is often 400 or specified)
                    tile_size = 400
                    h, w = img_bgr.shape[:2]
                    tiles_x = (w + tile_size - 1) // tile_size
                    tiles_y = (h + tile_size - 1) // tile_size
                    total_tiles = tiles_x * tiles_y

                    # Stage 1: 2x upscale
                    if upscale_callback:
                        upscale_callback({"stage": 1, "total_stages": 2, "tile": 0, "total_tiles": total_tiles})
                    
                    print("Upscaling stage 1/2 (2x) with tiled inference...", flush=True)
                    # Note: We can only accurately report tile progress if we override the internal loop, 
                    # but for now we report start/end of stage.
                    output_inter, _ = self._upscaler.enhance(img_bgr, outscale=2)
                    
                    if upscale_callback:
                        upscale_callback({"stage": 1, "total_stages": 2, "tile": total_tiles, "total_tiles": total_tiles})

                    # Mid-stage memory cleanup
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    # Stage 2: 2x upscale (Final 4x)
                    # New dimensions after stage 1
                    h2, w2 = output_inter.shape[:2]
                    tiles_x2 = (w2 + tile_size - 1) // tile_size
                    tiles_y2 = (h2 + tile_size - 1) // tile_size
                    total_tiles2 = tiles_x2 * tiles_y2

                    if upscale_callback:
                        upscale_callback({"stage": 2, "total_stages": 2, "tile": 0, "total_tiles": total_tiles2})

                    print("Upscaling stage 2/2 (2x) with tiled inference...", flush=True)
                    output, _ = self._upscaler.enhance(output_inter, outscale=2)
                    
                    if upscale_callback:
                        upscale_callback({"stage": 2, "total_stages": 2, "tile": total_tiles2, "total_tiles": total_tiles2})
                    
                    image = Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
            
            return image, seed
        except InterruptedError as e:
            print(f"[INFO] {e}")
            self.pipelines.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return "interrupted"
        except Exception as e:
            print(f"Image generation failed: {e}", flush=True)
            traceback.print_exc()
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Image-to-Image generation via ControlNet
    # ─────────────────────────────────────────────────────────────────────────
    def generate_image_from_image(self, image_bytes: bytes, prompt: str, strength: float = 0.75, upscale=False, enhance_prompt=False, seed=None, negative_prompt=None, preview_callback=None, upscale_callback=None):
        """
        Transform an uploaded image using Stable Diffusion + ControlNet (Canny).

        Args:
            image_bytes: raw bytes of the uploaded image file.
            prompt:      style / transformation prompt.
            strength:    denoising strength (0.0 – 1.0).
            upscale:     whether to upscale the result.
            enhance_prompt: whether to enhance the prompt.
            seed:        optional manual seed.

        Returns:
            (PIL Image, seed) on success, "interrupted" if stopped, or None on error.
        """
        self._interrupt = False

        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

        if enhance_prompt:
            # Img2Img uses SD 1.5 pipeline by default in this implementation
            enhanced_p, enhanced_n = self.enhance_prompt(prompt, model_id="runwayml/stable-diffusion-v1-5")
            prompt = enhanced_p
            negative_prompt = (negative_prompt + ", " + enhanced_n) if negative_prompt else enhanced_n
        else:
            # Minimal safe realism anchors
            base_quality = "photorealistic, sharp focus, natural lighting, realistic textures"
            prompt = f"{prompt}, {base_quality}"
            base_negative = "painterly, stylization, blurry, low quality"
            negative_prompt = (negative_prompt + ", " + base_negative) if negative_prompt else base_negative
        
        # ── Ensure pipeline is loaded ─────────────────────────────────────────
        if not self._load_img2img_pipeline():
            return None

        # ── Prepare input image ───────────────────────────────────────────────
        try:
            input_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            input_image = input_image.resize((512, 512))
        except Exception as e:
            print(f"[ERROR] Failed to open uploaded image: {e}", flush=True)
            return None

        # ── Canny edge map (control image) ────────────────────────────────────
        edge_image = self._extract_canny_edges(input_image)

        print(f"Running img2img generation (strength={strength})...", flush=True)

        def interrupt_callback(pipe, step_index, timestep, callback_kwargs):
            if self._interrupt:
                print(f"[img2img] Interrupted at step {step_index}", flush=True)
                raise InterruptedError("Generation stopped by user.")
            return callback_kwargs

        try:
            if self._interrupt:
                raise InterruptedError("Generation stopped by user before starting pipeline.")
                
            result = self._img2img_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=input_image,
                control_image=edge_image,
                strength=strength,
                num_inference_steps=25,
                guidance_scale=7.5,
                generator=generator,
                callback_on_step_end=interrupt_callback
            )
            image = result.images[0]

            if upscale:
                if self._load_upscaler():
                    print("Upscaling image with RealESRGAN...", flush=True)
                    img_np = np.array(image)
                    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    
                    # Estimate tiles
                    tile_size = 400
                    h, w = img_bgr.shape[:2]
                    tiles_x = (w + tile_size - 1) // tile_size
                    tiles_y = (h + tile_size - 1) // tile_size
                    total_tiles = tiles_x * tiles_y

                    # Stage 1: 2x upscale
                    if upscale_callback:
                        upscale_callback({"stage": 1, "total_stages": 2, "tile": 0, "total_tiles": total_tiles})

                    print("Upscaling stage 1/2 (2x) with tiled inference...", flush=True)
                    output_inter, _ = self._upscaler.enhance(img_bgr, outscale=2)
                    
                    if upscale_callback:
                        upscale_callback({"stage": 1, "total_stages": 2, "tile": total_tiles, "total_tiles": total_tiles})

                    # Mid-stage memory cleanup
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    # Stage 2: 2x upscale (Final 4x)
                    h2, w2 = output_inter.shape[:2]
                    tiles_x2 = (w2 + tile_size - 1) // tile_size
                    tiles_y2 = (h2 + tile_size - 1) // tile_size
                    total_tiles2 = tiles_x2 * tiles_y2

                    if upscale_callback:
                        upscale_callback({"stage": 2, "total_stages": 2, "tile": 0, "total_tiles": total_tiles2})

                    print("Upscaling stage 2/2 (2x) with tiled inference...", flush=True)
                    output, _ = self._upscaler.enhance(output_inter, outscale=2)
                    
                    if upscale_callback:
                        upscale_callback({"stage": 2, "total_stages": 2, "tile": total_tiles2, "total_tiles": total_tiles2})
                    
                    image = Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
            
            return image, seed
        except InterruptedError as e:
            print(f"[INFO] {e}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return "interrupted"
        except Exception as e:
            print(f"[ERROR] Img2Img generation failed: {e}")
            traceback.print_exc()
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Inpainting generation
    # ─────────────────────────────────────────────────────────────────────────
    def _load_inpaint_pipeline(self):
        if self._inpaint_pipe is not None:
            return True

        if len(self.pipelines) > 0 or self._img2img_pipe is not None:
            print("Cleaning up models to free RAM for inpainting...", flush=True)
            self._cleanup_memory(clear_detector=False)

        print("Loading Stable Diffusion 1.5 Inpainting pipeline...", flush=True)
        try:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            # Intelligent resolution for inpainting model
            original_id = "runwayml/stable-diffusion-inpainting"
            model_id = self._resolve_path(original_id)
            
            def load_with_retry(m_id):
                try:
                    # Try with safetensors first
                    return StableDiffusionInpaintPipeline.from_pretrained(
                        m_id,
                        torch_dtype=dtype,
                        variant="fp16" if torch.cuda.is_available() else None,
                        use_safetensors=True,
                        low_cpu_mem_usage=True,
                        safety_checker=None
                    )
                except Exception as e:
                    # If safetensors fail, try without (likely .bin weights)
                    print(f"Loading Notice: Safetensors load failed for {m_id}, trying standard weights... ({e})", flush=True)
                    return StableDiffusionInpaintPipeline.from_pretrained(
                        m_id,
                        torch_dtype=dtype,
                        variant="fp16" if torch.cuda.is_available() else None,
                        use_safetensors=False,
                        low_cpu_mem_usage=True,
                        safety_checker=None
                    )

            try:
                self._inpaint_pipe = load_with_retry(model_id)
            except Exception as e:
                if model_id != original_id:
                    print(f"Fallback: Local load failed for {model_id}, attempting remote load for {original_id}...", flush=True)
                    self._inpaint_pipe = load_with_retry(original_id)
                else:
                    raise e

            if self._inpaint_pipe:
                self._inpaint_pipe.enable_attention_slicing()
                self._inpaint_pipe.enable_vae_slicing()
                if torch.cuda.is_available():
                    self._inpaint_pipe.enable_sequential_cpu_offload()

            print("Inpainting pipeline ready.", flush=True)
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load inpainting pipeline: {e}", flush=True)
            traceback.print_exc()
            self._inpaint_pipe = None
            return False

    def generate_inpainting(self, image_bytes, mask_bytes, prompt, steps=None, guidance_scale=None, seed=None, negative_prompt=None, preview_callback=None, mask_blur=5):
        """
        Regenerate a portion of the image using a mask.
        """
        self._interrupt = False

        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

        # ── Ensure pipeline is loaded ─────────────────────────────────────────
        if not self._load_inpaint_pipeline():
            return None

        # ── Prepare input images ──────────────────────────────────────────────
        try:
            init_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            mask_image = Image.open(io.BytesIO(mask_bytes)).convert("L") # Mode L for 1-channel mask
            
            # Ensure same size
            if init_image.size != mask_image.size:
                mask_image = mask_image.resize(init_image.size)
            
            # Mask Size Protection: fallback if > 60%
            mask_data = np.array(mask_image)
            mask_ratio = np.sum(mask_data > 128) / mask_data.size
            if mask_ratio > 0.6:
                print(f"Mask ratio {mask_ratio:.2f} > 0.6. Falling back to full regeneration.", flush=True)
                return self.generate(prompt, model_id="runwayml/stable-diffusion-v1-5", seed=seed, negative_prompt=negative_prompt, preview_callback=preview_callback)

            # Apply blur to mask edges to prevent seams
            if mask_blur > 0:
                mask_np = np.array(mask_image)
                mask_np = cv2.GaussianBlur(mask_np, (mask_blur * 2 + 1, mask_blur * 2 + 1), 0)
                mask_image = Image.fromarray(mask_np)

        except Exception as e:
            print(f"[ERROR] Failed to process inpainting inputs: {e}", flush=True)
            return None

        # Parameter defaults
        if steps is None: steps = 30
        if guidance_scale is None: guidance_scale = 7.5

        def interrupt_callback(pipe, step_index, timestep, callback_kwargs):
            if self._interrupt:
                print(f"[inpaint] Interrupted at step {step_index}", flush=True)
                raise InterruptedError("Inpainting stopped by user.")
            
            if preview_callback:
                latents = callback_kwargs.get("latents")
                if latents is not None:
                    # Inpainting preview
                    b64_preview = self._decode_latents_to_base64(latents, pipe)
                    preview_callback({
                        "step": step_index + 1,
                        "total_steps": steps,
                        "preview": b64_preview
                    })
            return callback_kwargs

        print(f"Running inpainting (ratio={mask_ratio:.2f})...", flush=True)
        try:
            result = self._inpaint_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=init_image,
                mask_image=mask_image,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                callback_on_step_end=interrupt_callback
            )
            image = result.images[0]
            return image, seed
        except InterruptedError as e:
            print(f"[INFO] {e}")
            return "interrupted"
        except Exception as e:
            print(f"[ERROR] Inpainting failed: {e}")
            traceback.print_exc()
            return None
