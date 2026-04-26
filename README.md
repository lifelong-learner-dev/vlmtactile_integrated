# VLM Tactile Integrated

End-to-end pipeline that converts any image into a tactile graphic for visually impaired users. Combines a Vision-Language Model (VLM) for image understanding, FLUX for tactile image generation, and orinu_slice for G-code/BRF output.

## Pipeline Overview

```
Image Upload
    │
    ▼
[1] VLM Complexity Assessment (Qwen3.6-27B)
    │   → Simple or Complex?
    │
[2] VLM Accessibility Description (Korean)
    │   → Long / Medium / Short
    │
[3] VLM Tactile Prompt Generation (Complex only)
    │   → "How to simplify this image for tactile use"
    │
[4] FLUX img2img (FLUX.2 Klein 4B + LoRA)
    │   Simple  → img2img(original, base_prompt)
    │   Complex → img2img(original, VLM_simplification_prompt)
    │
[5] Post-processing
    │   → Line drawing (Canny edge)
    │   → Basic halftone (uniform dot grid)
    │   → Enhanced halftone (outline/fill separation)
    │
[6] G-code / BRF Generation (orinu_slice)
        → M-code for tactile printer
        → BRF / Unicode Braille
        → SVG dot preview
        → Coordinate text export
```

## Features

- **Complexity-aware pipeline**: Simple images use direct img2img; Complex images get VLM-guided simplification while preserving key content (text, main subjects)
- **3-level accessibility descriptions**: Detailed (8-item), Medium (3-4 paragraphs), Short (1-2 sentences) in Korean
- **Enhanced halftone mode**: Separates outline dots (larger, denser) from fill dots (smaller, sparser) for better tactile distinction
  - Stroke styles: single / double / triple dot rows along contours
  - Configurable dot density, fill spacing, and scale
- **Multiple output formats**: G-code (M-code), BRF, Unicode Braille, SVG preview, coordinate text
- **Web UI**: Drag-and-drop image upload with real-time settings and step-by-step result visualization

## Requirements

### Hardware
- NVIDIA GPU with ~66GB VRAM (Qwen 27B ~53GB + FLUX Klein ~13GB)
- Or use separate GPU allocation

### Software
```bash
conda create -n vlmtactile_int python=3.11
conda activate vlmtactile_int
pip install -r requirements.txt
```

### Dependencies
- [orinu_slice](https://github.com/your-org/orinu_slice) — G-code engine for tactile printers (must be at `/home/kgh/tactile_printer/orinu_slice`)
- Qwen3.6-27B — Auto-downloaded from HuggingFace
- FLUX.2 Klein 4B — Local path or HuggingFace fallback

## Quick Start

```bash
# Start the server
conda activate vlmtactile_int
python main.py
# Server runs at http://0.0.0.0:8088
```

Open `http://localhost:8088` in a browser to use the Web UI.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `POST` | `/analyze` | Full pipeline (image upload → G-code) |
| `POST` | `/generate` | Prompt-only mode (text → FLUX → G-code) |
| `POST` | `/api/complexity` | Complexity assessment only |
| `POST` | `/api/describe` | Accessibility description only |
| `POST` | `/api/tactile-prompt` | Tactile prompt generation only |
| `POST` | `/api/flux-generate` | FLUX image generation only |
| `POST` | `/api/process-to-gcode` | Tactile image → halftone → G-code |
| `GET` | `/health` | Server/model status |

## API Usage

See `client.py` for complete examples. Quick example:

```python
import requests

# Full pipeline
with open("image.jpg", "rb") as f:
    resp = requests.post("http://localhost:8088/api/process-to-gcode", files={"image": f}, data={
        "dot_spacing": 7,
        "halftone_mode": "enhanced",
        "stroke_style": "double",
        "fill_dot_spacing": 14,
    })
    print(resp.json()["dot_count"])
```

## Enhanced Halftone Parameters

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| `halftone_mode` | `basic` / `enhanced` | `basic` | Halftone algorithm |
| `dot_spacing` | 3–15 px | 7 | Outline dot density |
| `stroke_style` | `single` / `double` / `triple` | `single` | Outline dot row count |
| `fill_dot_spacing` | 7–30 px | 14 | Fill area dot density |
| `scale` | 0.5–2.0 | 1.0 | Image scale before halftone |

## Project Structure

```
vlmtactile_integrated/
├── main.py                 # FastAPI server, all endpoints
├── vlm_manager.py          # Qwen3.6-27B async inference queue
├── flux_manager.py         # FLUX Klein 4B img2img/text2img
├── tactile_processor.py    # Halftone conversion + dot extraction + coordinate mapping
├── gcode_generator.py      # G-code, BRF, SVG generation via orinu_slice
├── prompts.py              # VLM system prompts (complexity, description, tactile)
├── client.py               # API client examples
├── requirements.txt
├── templates/
│   └── index.html          # Web UI (Tailwind CSS)
└── static/
    └── style.css
```

## License

Internal research project.
