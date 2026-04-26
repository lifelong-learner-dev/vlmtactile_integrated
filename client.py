"""Example API client for VLM Tactile Integrated server.

Usage:
    python client.py                          # Run all examples
    python client.py health                   # Health check only
    python client.py process image.png        # Process a single image
    python client.py process image.png --enhanced  # With enhanced halftone
"""

import sys
import json
import base64
import argparse
import requests

BASE_URL = "http://localhost:8088"


def health_check():
    """Check if the server is running and models are loaded."""
    resp = requests.get(f"{BASE_URL}/health")
    resp.raise_for_status()
    data = resp.json()
    print(f"Status:     {data['status']}")
    print(f"VLM loaded: {data['vlm_loaded']}")
    print(f"FLUX loaded:{data['flux_loaded']}")
    print(f"Queue size: {data['vlm_queue_size']}")
    return data


def complexity_check(image_path: str) -> dict:
    """Assess image complexity (Simple/Complex)."""
    with open(image_path, "rb") as f:
        resp = requests.post(f"{BASE_URL}/api/complexity", files={"image": f})
    resp.raise_for_status()
    data = resp.json()
    print(f"Complexity:     {data['complexity']}")
    print(f"Reason:         {data['reason']}")
    print(f"Recommendation: {data['recommendation']}")
    return data


def describe_image(image_path: str, level: str = "short") -> dict:
    """Get accessibility description of an image."""
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/api/describe",
            files={"image": f},
            data={"level": level},
        )
    resp.raise_for_status()
    data = resp.json()
    print(f"Level: {data['level']}")
    print(f"Description:\n{data['description']}")
    return data


def generate_tactile_prompt(image_path: str) -> dict:
    """Generate a tactile simplification prompt from an image."""
    with open(image_path, "rb") as f:
        resp = requests.post(f"{BASE_URL}/api/tactile-prompt", files={"image": f})
    resp.raise_for_status()
    data = resp.json()
    print(f"Prompt:            {data['prompt']}")
    print(f"Negative elements: {data['negative_elements']}")
    return data


def flux_generate(image_path: str = None, prompt: str = "", mode: str = "img2img", seed: int = 15) -> bytes:
    """Generate a tactile image via FLUX.

    Args:
        image_path: Path to input image (for img2img mode).
        prompt: Text prompt (for text2img or combined with image).
        mode: "img2img" or "text2img".
        seed: Generation seed.

    Returns:
        PNG bytes of the generated image.
    """
    files = {}
    if image_path:
        files["image"] = open(image_path, "rb")

    resp = requests.post(
        f"{BASE_URL}/api/flux-generate",
        files=files if files else None,
        data={"prompt": prompt, "mode": mode, "seed": seed},
    )
    resp.raise_for_status()

    for f in files.values():
        f.close()

    data = resp.json()
    png_bytes = base64.b64decode(data["image_base64"])
    print(f"FLUX mode: {data['mode']}, seed: {data['seed']}, size: {len(png_bytes)} bytes")
    return png_bytes


def process_to_gcode(
    image_path: str,
    *,
    halftone_mode: str = "basic",
    dot_spacing: int = 7,
    stroke_style: str = "single",
    fill_dot_spacing: int = 14,
    scale: float = 1.0,
    output_format: str = "both",
    save_gcode: str = None,
    save_brf: str = None,
) -> dict:
    """Full post-processing: image → halftone → dots → G-code/BRF.

    Args:
        image_path: Path to tactile image (typically FLUX output).
        halftone_mode: "basic" or "enhanced".
        dot_spacing: Dot density for outlines (3-15 px).
        stroke_style: "single", "double", or "triple".
        fill_dot_spacing: Dot density for fill areas (7-30 px).
        scale: Image scale factor (0.5-2.0).
        output_format: "gcode", "brf", or "both".
        save_gcode: Optional path to save G-code file.
        save_brf: Optional path to save BRF file.

    Returns:
        Full response dict with dot_count, gcode_text, brf, etc.
    """
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/api/process-to-gcode",
            files={"image": f},
            data={
                "dot_spacing": dot_spacing,
                "dot_radius": 1,
                "halftone_mode": halftone_mode,
                "stroke_style": stroke_style,
                "fill_dot_spacing": fill_dot_spacing,
                "scale": scale,
                "format": output_format,
                "paper": "a4",
                "solenoid_mode": "quad",
            },
        )
    resp.raise_for_status()
    data = resp.json()

    print(f"Dot count:     {data['dot_count']}")
    print(f"Image size:    {data['image_size']}")
    print(f"Halftone mode: {data.get('halftone_mode', 'basic')}")
    if data.get("enhanced_info"):
        info = data["enhanced_info"]
        print(f"  Outline dots: {info['outline_count']}")
        print(f"  Fill dots:    {info['fill_count']}")
    if data.get("pages"):
        print(f"G-code pages:  {data['pages']}")

    if save_gcode and data.get("gcode_text"):
        with open(save_gcode, "w") as f:
            f.write(data["gcode_text"])
        print(f"G-code saved:  {save_gcode}")

    if save_brf and data.get("brf"):
        with open(save_brf, "w") as f:
            f.write(data["brf"])
        print(f"BRF saved:     {save_brf}")

    return data


def full_pipeline_example(image_path: str, enhanced: bool = False):
    """Run the complete pipeline step by step.

    This demonstrates how to call each API endpoint individually,
    which gives you full control over each stage.
    """
    print("=" * 60)
    print(f"Full Pipeline: {image_path}")
    print(f"Enhanced mode: {enhanced}")
    print("=" * 60)

    # Step 1: Health check
    print("\n[1] Health check")
    health_check()

    # Step 2: Complexity assessment
    print(f"\n[2] Complexity assessment")
    comp = complexity_check(image_path)

    # Step 3: Accessibility description
    print(f"\n[3] Accessibility description")
    describe_image(image_path, level="short")

    # Step 4: Tactile prompt (Complex only)
    if comp["complexity"] == "Complex":
        print(f"\n[4] Tactile prompt generation")
        generate_tactile_prompt(image_path)
    else:
        print(f"\n[4] Skipped (Simple image)")

    # Step 5: FLUX generation
    print(f"\n[5] FLUX image generation")
    flux_png = flux_generate(image_path, mode="img2img")
    flux_output = "flux_output.png"
    with open(flux_output, "wb") as f:
        f.write(flux_png)
    print(f"  Saved: {flux_output}")

    # Step 6: Post-processing → G-code
    print(f"\n[6] Post-processing → G-code")
    gcode_data = process_to_gcode(
        flux_output,
        halftone_mode="enhanced" if enhanced else "basic",
        dot_spacing=7,
        stroke_style="double" if enhanced else "single",
        fill_dot_spacing=14,
        save_gcode="output.gcode",
        save_brf="output.brf",
    )

    # Save step images
    if "step_images" in gcode_data:
        for name, b64 in gcode_data["step_images"].items():
            fname = f"step_{name}.png"
            with open(fname, "wb") as f:
                f.write(base64.b64decode(b64))
            print(f"  Saved: {fname}")

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VLM Tactile Integrated API Client")
    parser.add_argument("command", nargs="?", default="health",
                        choices=["health", "process", "complexity", "describe", "prompt"],
                        help="Command to run")
    parser.add_argument("image", nargs="?", help="Image file path")
    parser.add_argument("--enhanced", action="store_true", help="Use enhanced halftone mode")
    parser.add_argument("--level", default="short", choices=["short", "medium", "long"],
                        help="Description level")
    parser.add_argument("--url", default=BASE_URL, help="Server URL")

    args = parser.parse_args()
    BASE_URL = args.url

    if args.command == "health":
        health_check()

    elif args.command == "process":
        if not args.image:
            print("Error: image path required for 'process' command")
            sys.exit(1)
        full_pipeline_example(args.image, enhanced=args.enhanced)

    elif args.command == "complexity":
        if not args.image:
            print("Error: image path required")
            sys.exit(1)
        complexity_check(args.image)

    elif args.command == "describe":
        if not args.image:
            print("Error: image path required")
            sys.exit(1)
        describe_image(args.image, level=args.level)

    elif args.command == "prompt":
        if not args.image:
            print("Error: image path required")
            sys.exit(1)
        generate_tactile_prompt(args.image)
