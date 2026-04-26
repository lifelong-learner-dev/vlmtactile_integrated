# Technical Documentation — VLM Tactile Integrated

## Architecture

### System Components

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Server (port 8088)            │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐ │
│  │  VLM Manager  │  │ FLUX Manager │  │   Tactile     │ │
│  │  (Qwen 27B)   │  │ (Klein 4B)   │  │  Processor    │ │
│  │  ~53GB VRAM   │  │  ~13GB VRAM  │  │  (CPU/OpenCV) │ │
│  └──────┬───────┘  └──────┬───────┘  └───────┬───────┘ │
│         │                  │                   │         │
│         ▼                  ▼                   ▼         │
│  asyncio.Queue     Lazy Singleton     G-code Generator  │
│  + Event (1 req)   (first request)    (orinu_slice)     │
└─────────────────────────────────────────────────────────┘
```

### Concurrency Model

- **VLM**: Uses `asyncio.Queue` + `asyncio.Event` to process one inference at a time. Prevents GPU OOM from concurrent requests. Each request is queued and the caller awaits an `Event` that fires when inference completes.
- **FLUX**: Lazy singleton pattern. The pipeline loads on the first request (~2s) and stays in GPU memory. Called via `loop.run_in_executor()` to avoid blocking the event loop.
- **Post-processing**: Pure CPU (OpenCV). Also runs in executor to not block.

---

## Pipeline Stages (Detailed)

### Stage 1: Complexity Assessment

- **Model**: Qwen3.6-27B (vision-language)
- **Input**: User-uploaded image (base64-encoded)
- **Output**: `Simple` or `Complex` classification with reason
- **Temperature**: 0.3 (deterministic)
- **Max tokens**: 256

**Simple criteria**: Icons, logos, line drawings, diagrams, high-contrast images
**Complex criteria**: Photographs, paintings, busy scenes, gradients, overlapping elements

### Stage 2: Accessibility Description

- **Levels**: Long (2048 tokens, 8-item structured), Medium (512 tokens, 3-4 paragraphs), Short (128 tokens, 1-2 sentences)
- **Language**: Korean
- **Temperature**: 0.7
- **Purpose**: Screen reader-compatible text alternative (independent from FLUX generation)

### Stage 3: Tactile Prompt Generation (Complex only)

- **Trigger**: Only when complexity == "Complex"
- **Purpose**: Guide FLUX img2img on HOW to simplify the image
- **Key principle**: **Preserve content, simplify style**
  - Keep: main subject, text, logos, spatial layout
  - Remove: colors, gradients, shadows, complex backgrounds
  - Convert to: bold black outlines on white background
- **Output format**: `PROMPT: ...` and `NEGATIVE_ELEMENTS: ...`
- **Temperature**: 0.7
- **Max tokens**: 1024

### Stage 4: FLUX Image Generation

- **Model**: FLUX.2 Klein 4B (+ optional LoRA)
- **Mode**: Always `img2img` (original image + prompt)
  - Simple: `img2img(original, base_tactile_prompt, seed=15)`
  - Complex: `img2img(original, VLM_prompt + base_tactile_prompt, seed=15)`
- **Base prompt**: `"a tactile graphic, high contrast, raised line drawing, embossed illustration, clear bold outlines, simplified"`
- **Parameters**: `num_inference_steps=4`, `guidance_scale=1.0`, `768x768`
- **Seed**: Fixed at 15 for reproducibility (same image + same prompt = same result)

### Stage 5: Post-processing

#### 5a. Line Drawing (image_to_lines)
- Binary threshold → Canny edge detection → Optional dilation
- Output: White background with black edges

#### 5b. Basic Halftone (image_to_halftone)
- Grid sampling at `dot_spacing` intervals
- Each grid cell: compute mean brightness → if < 180, place dot at center
- All dots same size (`dot_radius`)

#### 5c. Enhanced Halftone (image_to_halftone_enhanced)
- **Outline/fill separation** via Canny + contour detection
- **Outline rendering**:
  - `cv2.findContours()` on dilated edge mask (5x5 kernel)
  - Walk each contour, sample points at `dot_spacing` intervals
  - Outline dots use **larger radius** (`dot_radius * 2`, minimum 2px)
  - Double/triple stroke: compute local normal vector at each point, offset additional dot rows
- **Fill rendering**:
  - Grid sampling within `fill_mask` (dark pixels minus outline)
  - Fill dots use **smaller radius** (`dot_radius`, minimum 1px)
  - Sparser grid (`fill_dot_spacing`, default 2x outline spacing)
- **Scale**: Optional resize before processing

#### 5d. Dot Extraction
- Connected components analysis on halftone image
- Extract centroids of dark blobs (area filter: 3–10000 px)
- Alternative: subsampled pixel extraction for line mode

#### 5e. Coordinate Mapping
- Pixel coordinates → mm positions on A4 paper
- Uniform scaling to fit within printable area, centered
- Output: `List[GraphicPoint(x_mm, y_mm, side)]`

### Stage 6: G-code / BRF Generation

All handled by `orinu_slice` library:

- **M-code**: `PageComposer.compose()` → solenoid commands for tactile printer
  - Modes: single, dual, quad solenoid
  - Speed multiplier support
- **BRF**: Snap dots onto 6-dot braille cell grid → ASCII BRF encoding
- **Unicode Braille**: Same grid → Unicode U+2800 block characters
- **SVG Preview**: Dot positions rendered as circles on A4 paper outline
- **Coordinate Text**: Plain `x_mm y_mm side` format

---

## Key Technical Decisions

### Why img2img for both Simple and Complex?

**Previous approach**: Simple → img2img, Complex → text2img
**Problem**: text2img discards the original image entirely. VLM generates different prompts each run → FLUX produces completely different images even with same seed.
**Current approach**: Always img2img. Complex images get an additional VLM-generated simplification prompt that guides FLUX on what to preserve and what to simplify. Result: consistent output anchored to the original image.

### Why separate outline and fill dots?

Uniform halftone (all same-size dots at same spacing) is hard to distinguish by touch — the user cannot tell where an outline ends and a fill area begins. The enhanced halftone uses:
- **Larger, denser** dots for outlines → clearly raised lines
- **Smaller, sparser** dots for fill → subtle texture indicating filled areas
- This follows tactile graphic design best practices (BANA guidelines)

### Why asyncio.Queue for VLM?

Qwen3.6-27B uses ~53GB VRAM. Running two concurrent inferences would OOM. The queue ensures strictly sequential processing. The `Event`-based notification pattern allows the FastAPI endpoint to `await` without blocking other requests.

### Why lazy loading for FLUX?

FLUX uses ~13GB VRAM. Loading at startup would delay server readiness by ~3s. Lazy loading on first request means the server is immediately available for VLM-only operations (complexity check, description).

---

## Configuration Reference

### Environment
- **Conda env**: `vlmtactile_int`
- **Python**: 3.11+
- **Port**: 8088

### Model Paths
- **Qwen VLM**: `Qwen/Qwen3.6-27B` (HuggingFace auto-download)
- **FLUX Klein**: `/projects/ghk_project/models/FLUX.2-klein-4B` (local) or `black-forest-labs/FLUX.2-klein-4B` (fallback)
- **LoRA**: `/projects/ghk_project/project/lora_v2/output/model1_text2img` (optional)

### External Dependencies
- **orinu_slice**: `/home/kgh/tactile_printer/orinu_slice` (added to `sys.path` at runtime)

### Server Logs
- Stdout/stderr: `/tmp/vlmtactile_int.log`
- Start command: `nohup python main.py > /tmp/vlmtactile_int.log 2>&1 &`

---

## API Request/Response Examples

### POST /analyze (Full pipeline)

**Request** (multipart/form-data):
```
image: <file>
description_level: "short" | "medium" | "long"
halftone_mode: "basic" | "enhanced"
dot_spacing: 7
stroke_style: "single" | "double" | "triple"
fill_dot_spacing: 14
scale: 1.0
```

**Response**: HTML page with all results embedded.

### POST /api/process-to-gcode (JSON API)

**Request** (multipart/form-data):
```
image: <file>
mode: "dots" | "lines"
format: "gcode" | "brf" | "both"
paper: "a4"
dot_spacing: 7
dot_radius: 1
halftone_mode: "basic" | "enhanced"
stroke_style: "single"
fill_dot_spacing: 14
scale: 1.0
solenoid_mode: "quad"
speed_multiplier: 1.0
snap_radius: 3.5
```

**Response** (JSON):
```json
{
  "dot_count": 2501,
  "image_size": {"width": 768, "height": 768},
  "halftone_mode": "enhanced",
  "enhanced_info": {"outline_count": 1847, "fill_count": 654},
  "step_images": {
    "halftone": "<base64>",
    "dots": "<base64>",
    "enhanced_dots": "<base64>"
  },
  "gcode_text": "...",
  "pages": 1,
  "solenoid_mode": "quad",
  "brf": "...",
  "brf_unicode": "...",
  "dot_preview_svg": "...",
  "free_txt": "..."
}
```
