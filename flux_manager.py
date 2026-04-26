"""FLUX Klein 4B pipeline manager — img2img + text2img modes.

Based on tactile_flux_gcode/tactile_converter.py with text2img added.

Two modes:
  - img2img(image_bytes, prompt, seed) — Simple images: original + tactile prompt
  - text2img(prompt, seed)             — Complex images / prompt-only: from text prompt
"""

from __future__ import annotations

import io
import gc
import logging
from typing import Optional

logger = logging.getLogger(__name__)

_flux_pipe = None


def _get_flux_pipe():
    """FLUX Klein + LoRA pipeline (singleton, lazy loaded)."""
    global _flux_pipe
    if _flux_pipe is not None:
        return _flux_pipe

    import torch
    from diffusers import Flux2KleinPipeline

    import os

    # Local path (GPU server) or HuggingFace repo ID (fallback)
    local_model_path = "/projects/ghk_project/models/FLUX.2-klein-4B"
    hf_repo_id = "black-forest-labs/FLUX.2-klein-4B"
    lora_path = "/projects/ghk_project/project/lora_v2/output/model1_text2img"

    model_path = local_model_path if os.path.isdir(local_model_path) else hf_repo_id

    logger.info(f"Loading FLUX Klein 4B from {model_path}...")
    _flux_pipe = Flux2KleinPipeline.from_pretrained(
        model_path, torch_dtype=torch.bfloat16)
    _flux_pipe.to("cuda")

    if os.path.exists(os.path.join(lora_path, "pytorch_lora_weights.safetensors")):
        _flux_pipe.load_lora_weights(lora_path)
        logger.info("LoRA weights loaded")
    else:
        logger.info("LoRA weights not found, using base model only")

    logger.info("FLUX Klein ready (~13GB VRAM)")
    return _flux_pipe


def is_loaded() -> bool:
    """Check if FLUX pipeline is currently loaded."""
    return _flux_pipe is not None


def unload_flux():
    """Release GPU memory."""
    global _flux_pipe
    if _flux_pipe is not None:
        del _flux_pipe
        _flux_pipe = None
        import torch
        torch.cuda.empty_cache()
        gc.collect()


def img2img(image_bytes: bytes, prompt: str = "", seed: int = 15) -> bytes:
    """Original image + prompt -> tactile graphic via FLUX img2img.

    Used for Simple complexity images.

    Args:
        image_bytes: Original image PNG/JPG bytes.
        prompt: Additional prompt (optional).
        seed: Generation seed (default 15).

    Returns:
        Tactile graphic PNG bytes.
    """
    import torch
    from PIL import Image

    pipe = _get_flux_pipe()

    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    pil_image = pil_image.resize((768, 768))

    base_prompt = "a tactile graphic, high contrast, raised line drawing, embossed illustration, clear bold outlines, simplified"
    full_prompt = f"{prompt}, {base_prompt}" if prompt else base_prompt

    generator = torch.Generator(device="cuda").manual_seed(seed)

    output = pipe(
        prompt=full_prompt,
        image=pil_image,
        num_inference_steps=4,
        guidance_scale=1.0,
        generator=generator,
        height=768, width=768,
    )

    buf = io.BytesIO()
    output.images[0].save(buf, format="PNG")
    return buf.getvalue()


def text2img(prompt: str, seed: int = 15) -> bytes:
    """Text prompt only -> tactile graphic via FLUX text2img.

    Used for Complex images (VLM-generated prompt) or prompt-only mode.

    Args:
        prompt: Full tactile prompt for generation.
        seed: Generation seed (default 15).

    Returns:
        Tactile graphic PNG bytes.
    """
    import torch

    pipe = _get_flux_pipe()

    base_prompt = "a tactile graphic, high contrast, raised line drawing, embossed illustration, clear bold outlines, simplified"
    full_prompt = f"{prompt}, {base_prompt}" if prompt else base_prompt

    generator = torch.Generator(device="cuda").manual_seed(seed)

    output = pipe(
        prompt=full_prompt,
        num_inference_steps=4,
        guidance_scale=1.0,
        generator=generator,
        height=768, width=768,
    )

    buf = io.BytesIO()
    output.images[0].save(buf, format="PNG")
    return buf.getvalue()
