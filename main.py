"""VLM Tactile Integrated — Full pipeline FastAPI service.

Pipeline: Image → VLM complexity → 3-level description → tactile prompt → FLUX → post-processing → G-code/BRF

Endpoints:
  GET  /                   — Web UI
  POST /analyze            — Full pipeline (image upload)
  POST /generate           — Prompt-only mode (text → FLUX → G-code)
  POST /api/complexity     — Complexity assessment only
  POST /api/describe       — Accessibility description only
  POST /api/tactile-prompt — Tactile prompt generation only
  POST /api/flux-generate  — FLUX image generation only
  POST /api/process-to-gcode — Tactile image → G-code
  GET  /health             — Server/model status
"""

from __future__ import annotations

import io
import sys
import base64
import logging
import asyncio
import pathlib
from contextlib import asynccontextmanager

# orinu_slice must be importable before other local modules
sys.path.insert(0, "/home/kgh/tactile_printer/orinu_slice")

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from vlm_manager import VLMManager
import flux_manager
from tactile_processor import (
    process_tactile_to_gcode_data,
    image_to_halftone,
    image_to_halftone_enhanced,
    image_to_lines,
    numpy_to_png_bytes,
    load_image_bytes,
)
from gcode_generator import (
    generate_mcode,
    generate_brf,
    generate_unicode_brf,
    generate_dot_preview_svg,
    generate_free_txt,
    mcode_pages_to_string,
    parse_solenoid_mode,
)
from orinu_slice.config.paper import get_paper
from prompts import (
    COMPLEXITY_ASSESSMENT_PROMPT,
    DESCRIPTION_PROMPTS,
    DESCRIPTION_MAX_TOKENS,
    TACTILE_PROMPT_GENERATION_PROMPT,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

_HERE = pathlib.Path(__file__).resolve().parent

vlm = VLMManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("Starting VLM Tactile Integrated Server")
    logger.info("=" * 60)

    vlm.load_model("Qwen/Qwen3.6-27B")
    vlm.processing_task = asyncio.create_task(vlm.start_processing())

    logger.info("VLM loaded, inference worker started")
    logger.info("FLUX Klein will be lazy-loaded on first request")
    logger.info("Server ready at http://0.0.0.0:8088")
    logger.info("=" * 60)
    yield
    if vlm.processing_task:
        vlm.processing_task.cancel()


app = FastAPI(title="VLM Tactile Integrated", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
templates = Jinja2Templates(directory=_HERE / "templates")


# ── Helper functions ──────────────────────────────────────────────


def _build_image_messages(system_prompt: str, image_b64: str, img_format: str) -> list:
    """Build VLM message with image."""
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": f"data:image/{img_format};base64,{image_b64}",
                },
                {
                    "type": "text",
                    "text": "이 이미지를 분석해주세요.",
                },
            ],
        },
    ]


def _parse_complexity(raw: str) -> dict:
    """Parse complexity assessment output."""
    result = {"complexity": "Complex", "reason": "", "recommendation": "", "raw": raw}
    for line in raw.strip().splitlines():
        line_s = line.strip()
        upper = line_s.upper()
        if upper.startswith("COMPLEXITY:"):
            val = line_s[len("COMPLEXITY:"):].strip()
            result["complexity"] = "Simple" if "simple" in val.lower() else "Complex"
        elif upper.startswith("REASON:"):
            result["reason"] = line_s[len("REASON:"):].strip()
        elif upper.startswith("RECOMMENDATION:"):
            result["recommendation"] = line_s[len("RECOMMENDATION:"):].strip()
    return result


def _parse_tactile_prompt(raw: str) -> dict:
    """Parse tactile prompt output."""
    result = {"prompt": "", "negative_elements": "", "raw": raw}
    for line in raw.strip().splitlines():
        line_s = line.strip()
        upper = line_s.upper()
        if upper.startswith("PROMPT:"):
            result["prompt"] = line_s[len("PROMPT:"):].strip()
        elif upper.startswith("NEGATIVE_ELEMENTS:"):
            result["negative_elements"] = line_s[len("NEGATIVE_ELEMENTS:"):].strip()
    return result


def _image_to_b64(image_bytes: bytes) -> tuple[str, str]:
    """Read image bytes and return (base64_str, format)."""
    img = Image.open(io.BytesIO(image_bytes))
    img_format = (img.format or "jpeg").lower()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    return image_b64, img_format


def _run_gcode_pipeline(
    graphic_points,
    *,
    paper_name: str = "a4",
    solenoid_mode_str: str = "quad",
    speed_multiplier: float = 1.0,
    snap_radius: float = 3.5,
    output_format: str = "both",
) -> dict:
    """Generate G-code/BRF from graphic points."""
    paper = get_paper(paper_name)
    result = {}

    if output_format in ("gcode", "both"):
        sol_mode = parse_solenoid_mode(solenoid_mode_str)
        pages = generate_mcode(graphic_points, paper=paper, speed_multiplier=speed_multiplier,
                               solenoid_mode=sol_mode)
        result["mcode"] = [list(page) for page in pages]
        result["pages"] = len(pages)
        result["solenoid_mode"] = solenoid_mode_str
        result["gcode_text"] = mcode_pages_to_string(pages)

    if output_format in ("brf", "both"):
        result["brf"] = generate_brf(graphic_points, paper=paper, snap_radius=snap_radius)
        result["brf_unicode"] = generate_unicode_brf(graphic_points, paper=paper, snap_radius=snap_radius)

    result["dot_preview_svg"] = generate_dot_preview_svg(graphic_points, paper=paper)
    result["free_txt"] = generate_free_txt(graphic_points, paper=paper)

    return result


# ── Web UI ────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


# ── POST /analyze — Full pipeline ────────────────────────────────


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(
    request: Request,
    image: UploadFile = File(...),
    description_level: str = Form("long"),
    halftone_mode: str = Form("basic"),
    dot_spacing: int = Form(7),
    stroke_style: str = Form("single"),
    fill_dot_spacing: int = Form(14),
    scale: float = Form(1.0),
):
    """Full pipeline: image → complexity → description → tactile prompt → FLUX → G-code."""
    try:
        image_bytes = await image.read()
        image_b64, img_format = _image_to_b64(image_bytes)

        # Validate description level
        if description_level not in DESCRIPTION_PROMPTS:
            description_level = "long"

        # [1] Complexity assessment
        logger.info("[1/4] Complexity assessment...")
        complexity_messages = _build_image_messages(COMPLEXITY_ASSESSMENT_PROMPT, image_b64, img_format)
        complexity_raw = await vlm.queue_inference(complexity_messages, max_tokens=256, temperature=0.3)
        complexity = _parse_complexity(complexity_raw)
        logger.info(f"  → {complexity['complexity']}")

        # [2] Accessibility description
        logger.info(f"[2/4] Accessibility description ({description_level})...")
        desc_prompt = DESCRIPTION_PROMPTS[description_level]
        desc_max_tokens = DESCRIPTION_MAX_TOKENS[description_level]
        desc_messages = _build_image_messages(desc_prompt, image_b64, img_format)
        description = await vlm.queue_inference(desc_messages, max_tokens=desc_max_tokens, temperature=0.7)
        logger.info("  → Description done")

        # [3] Tactile prompt generation (Complex only; Simple uses base prompt)
        tactile_data = {"prompt": "", "negative_elements": "", "raw": ""}
        if complexity["complexity"] == "Complex":
            logger.info("[3/4] Tactile prompt generation...")
            tactile_messages = _build_image_messages(TACTILE_PROMPT_GENERATION_PROMPT, image_b64, img_format)
            tactile_raw = await vlm.queue_inference(tactile_messages, max_tokens=1024, temperature=0.7)
            tactile_data = _parse_tactile_prompt(tactile_raw)
            logger.info("  → Tactile prompt done")
        else:
            logger.info("[3/4] Simple image — using default tactile prompt")

        # [4] FLUX image generation (always img2img: original image + prompt)
        logger.info("[4/4] FLUX image generation...")
        loop = asyncio.get_event_loop()
        flux_prompt = tactile_data["prompt"] if tactile_data["prompt"] else ""
        flux_bytes = await loop.run_in_executor(
            None, flux_manager.img2img, image_bytes, flux_prompt, 15
        )
        flux_b64 = base64.b64encode(flux_bytes).decode("utf-8")
        logger.info("  → FLUX generation done")

        # [5] Post-processing: halftone → dots → G-code
        logger.info(f"[5/5] Post-processing pipeline (halftone_mode={halftone_mode})...")
        proc_data = await loop.run_in_executor(
            None,
            lambda: process_tactile_to_gcode_data(
                flux_bytes,
                dot_spacing=dot_spacing,
                halftone_mode=halftone_mode,
                stroke_style=stroke_style,
                fill_dot_spacing=fill_dot_spacing,
                scale=scale,
            ),
        )

        gcode_data = _run_gcode_pipeline(proc_data["graphic_points"])

        halftone_b64 = base64.b64encode(proc_data["halftone_bytes"]).decode("utf-8")
        dots_b64 = base64.b64encode(proc_data["dots_bytes"]).decode("utf-8")
        logger.info(f"  → {proc_data['dot_count']} dots extracted, G-code generated")

        context = {
            "mode": "analyze",
            "image_url": f"data:image/{img_format};base64,{image_b64}",
            "complexity": complexity,
            "description_level": description_level,
            "description": description,
            "tactile_prompt": tactile_data["prompt"],
            "negative_elements": tactile_data["negative_elements"],
            "tactile_raw": tactile_data["raw"],
            "flux_image_url": f"data:image/png;base64,{flux_b64}",
            "halftone_url": f"data:image/png;base64,{halftone_b64}",
            "dots_url": f"data:image/png;base64,{dots_b64}",
            "dot_count": proc_data["dot_count"],
            "gcode_data": gcode_data,
            "halftone_mode": halftone_mode,
            "dot_spacing": dot_spacing,
            "stroke_style": stroke_style,
            "fill_dot_spacing": fill_dot_spacing,
            "scale": scale,
        }

        if proc_data.get("enhanced_dots_bytes"):
            enhanced_b64 = base64.b64encode(proc_data["enhanced_dots_bytes"]).decode("utf-8")
            context["enhanced_dots_url"] = f"data:image/png;base64,{enhanced_b64}"
            context["enhanced_info"] = proc_data["enhanced_info"]

        return templates.TemplateResponse(request, "index.html", context)

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.error(f"Error in /analyze: {tb}")
        return templates.TemplateResponse(request, "index.html", {
            "error": str(e),
        })


# ── POST /generate — Prompt-only mode ────────────────────────────


@app.post("/generate", response_class=HTMLResponse)
async def generate(
    request: Request,
    prompt: str = Form(...),
    halftone_mode: str = Form("basic"),
    dot_spacing: int = Form(7),
    stroke_style: str = Form("single"),
    fill_dot_spacing: int = Form(14),
    scale: float = Form(1.0),
):
    """Prompt-only: text → FLUX text2img → post-processing → G-code."""
    try:
        logger.info(f"[generate] Prompt: {prompt[:80]}...")

        # FLUX text2img
        loop = asyncio.get_event_loop()
        flux_bytes = await loop.run_in_executor(
            None, flux_manager.text2img, prompt, 15
        )
        flux_b64 = base64.b64encode(flux_bytes).decode("utf-8")

        # Post-processing
        proc_data = await loop.run_in_executor(
            None,
            lambda: process_tactile_to_gcode_data(
                flux_bytes,
                dot_spacing=dot_spacing,
                halftone_mode=halftone_mode,
                stroke_style=stroke_style,
                fill_dot_spacing=fill_dot_spacing,
                scale=scale,
            ),
        )

        gcode_data = _run_gcode_pipeline(proc_data["graphic_points"])

        halftone_b64 = base64.b64encode(proc_data["halftone_bytes"]).decode("utf-8")
        dots_b64 = base64.b64encode(proc_data["dots_bytes"]).decode("utf-8")

        context = {
            "mode": "generate",
            "prompt_input": prompt,
            "flux_image_url": f"data:image/png;base64,{flux_b64}",
            "halftone_url": f"data:image/png;base64,{halftone_b64}",
            "dots_url": f"data:image/png;base64,{dots_b64}",
            "dot_count": proc_data["dot_count"],
            "gcode_data": gcode_data,
            "halftone_mode": halftone_mode,
            "dot_spacing": dot_spacing,
            "stroke_style": stroke_style,
            "fill_dot_spacing": fill_dot_spacing,
            "scale": scale,
        }

        if proc_data.get("enhanced_dots_bytes"):
            enhanced_b64 = base64.b64encode(proc_data["enhanced_dots_bytes"]).decode("utf-8")
            context["enhanced_dots_url"] = f"data:image/png;base64,{enhanced_b64}"
            context["enhanced_info"] = proc_data["enhanced_info"]

        return templates.TemplateResponse(request, "index.html", context)

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.error(f"Error in /generate: {tb}")
        return templates.TemplateResponse(request, "index.html", {
            "error": str(e),
        })


# ── Individual API endpoints (JSON) ──────────────────────────────


@app.post("/api/complexity")
async def api_complexity(image: UploadFile = File(...)):
    """Image complexity assessment only."""
    try:
        image_bytes = await image.read()
        image_b64, img_format = _image_to_b64(image_bytes)

        messages = _build_image_messages(COMPLEXITY_ASSESSMENT_PROMPT, image_b64, img_format)
        raw = await vlm.queue_inference(messages, max_tokens=256, temperature=0.3)
        return _parse_complexity(raw)

    except Exception as e:
        logger.exception("api/complexity failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/describe")
async def api_describe(
    image: UploadFile = File(...),
    level: str = Form("long"),
):
    """Accessibility description only."""
    try:
        if level not in DESCRIPTION_PROMPTS:
            level = "long"

        image_bytes = await image.read()
        image_b64, img_format = _image_to_b64(image_bytes)

        prompt = DESCRIPTION_PROMPTS[level]
        max_tokens = DESCRIPTION_MAX_TOKENS[level]
        messages = _build_image_messages(prompt, image_b64, img_format)
        description = await vlm.queue_inference(messages, max_tokens=max_tokens, temperature=0.7)

        return {"level": level, "description": description}

    except Exception as e:
        logger.exception("api/describe failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/tactile-prompt")
async def api_tactile_prompt(image: UploadFile = File(...)):
    """Tactile prompt generation only."""
    try:
        image_bytes = await image.read()
        image_b64, img_format = _image_to_b64(image_bytes)

        messages = _build_image_messages(TACTILE_PROMPT_GENERATION_PROMPT, image_b64, img_format)
        raw = await vlm.queue_inference(messages, max_tokens=1024, temperature=0.7)
        return _parse_tactile_prompt(raw)

    except Exception as e:
        logger.exception("api/tactile-prompt failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/flux-generate")
async def api_flux_generate(
    image: UploadFile = File(None),
    prompt: str = Form(""),
    mode: str = Form("img2img"),
    seed: int = Form(15),
):
    """FLUX image generation (img2img or text2img)."""
    try:
        loop = asyncio.get_event_loop()

        if mode == "img2img" and image:
            image_bytes = await image.read()
            flux_bytes = await loop.run_in_executor(
                None, flux_manager.img2img, image_bytes, prompt, seed
            )
        elif prompt:
            flux_bytes = await loop.run_in_executor(
                None, flux_manager.text2img, prompt, seed
            )
        else:
            raise HTTPException(status_code=400, detail="Provide image (img2img) or prompt (text2img)")

        flux_b64 = base64.b64encode(flux_bytes).decode("utf-8")
        return {"image_base64": flux_b64, "mode": mode, "seed": seed}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("api/flux-generate failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/process-to-gcode")
async def api_process_to_gcode(
    image: UploadFile = File(...),
    mode: str = Form("dots"),
    format: str = Form("both"),
    paper: str = Form("a4"),
    dot_spacing: int = Form(7),
    dot_radius: int = Form(1),
    solenoid_mode: str = Form("quad"),
    speed_multiplier: float = Form(1.0),
    snap_radius: float = Form(3.5),
    halftone_mode: str = Form("basic"),
    stroke_style: str = Form("single"),
    fill_dot_spacing: int = Form(14),
    scale: float = Form(1.0),
):
    """Tactile image → halftone → dots → G-code/BRF."""
    try:
        image_bytes = await image.read()
        loop = asyncio.get_event_loop()

        proc_data = await loop.run_in_executor(
            None,
            lambda: process_tactile_to_gcode_data(
                image_bytes,
                mode=mode,
                dot_spacing=dot_spacing,
                dot_radius=dot_radius,
                paper=get_paper(paper),
                halftone_mode=halftone_mode,
                stroke_style=stroke_style,
                fill_dot_spacing=fill_dot_spacing,
                scale=scale,
            ),
        )

        gcode_data = _run_gcode_pipeline(
            proc_data["graphic_points"],
            paper_name=paper,
            solenoid_mode_str=solenoid_mode,
            speed_multiplier=speed_multiplier,
            snap_radius=snap_radius,
            output_format=format,
        )

        # Add step images as base64
        step_images = {
            "halftone": base64.b64encode(proc_data["halftone_bytes"]).decode("utf-8"),
            "dots": base64.b64encode(proc_data["dots_bytes"]).decode("utf-8"),
        }

        if proc_data.get("enhanced_dots_bytes"):
            step_images["enhanced_dots"] = base64.b64encode(proc_data["enhanced_dots_bytes"]).decode("utf-8")

        result = {
            "dot_count": proc_data["dot_count"],
            "image_size": proc_data["image_size"],
            "step_images": step_images,
            "halftone_mode": halftone_mode,
            **gcode_data,
        }

        if proc_data.get("enhanced_info"):
            result["enhanced_info"] = proc_data["enhanced_info"]

        return result

    except Exception as e:
        logger.exception("api/process-to-gcode failed")
        raise HTTPException(status_code=500, detail=str(e))


# ── Health check ──────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "vlm_loaded": vlm.model is not None,
        "vlm_queue_size": vlm.request_queue.qsize(),
        "flux_loaded": flux_manager.is_loaded(),
    }


# ── Entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8088)
