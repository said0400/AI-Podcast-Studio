#!/usr/bin/env python
"""Turn image-generator output into a ready character folder.

Input: a folder of images named after the layers (see docs/character_art_prompt.md),
each on a flat chroma-key background (or already transparent). For each image the
script removes the background (with edge de-spill), pads/resizes to a artboard (default 1024x768),
splits two-sided arm/hand sheets into left/right layers, optionally mirrors a missing
side, aligns small face parts to a common anchor, validates names, warns about layers
that touch the artboard edge (raised arms would be clipped) and writes preview frames
rendered by the real rig so you can judge alignment at a glance.

  python scripts/prepare_layers.py generated/char_1 assets/characters/char_1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from ai_podcast_studio.animation import (EXPRESSIONS, HAND_POSES, LAYER_NAMES, LEGACY_HAND_LAYERS,
                                         OPTIONAL_LAYER_NAMES, CharacterRig, auto_pivot)

SPLIT_SHEETS = {
    "arms_upper": ("arm_L_upper", "arm_R_upper"),
    "arms_lower": ("arm_L_lower", "arm_R_lower"),
    **{f"hands_{pose}": (f"hand_L_{pose}", f"hand_R_{pose}") for pose in HAND_POSES},
}
EDGE_WARN_EXEMPT = ("body",)  # the body may legitimately reach the bottom edge
IGNORED_INPUTS = {"master"}


def parse_key(value: str) -> tuple[int, int, int] | None:
    if value.lower() == "auto":
        return None
    text = value.lstrip("#")
    if len(text) != 6:
        raise ValueError("--key must be 'auto' or a hex colour like #00FF00")
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def detect_key(rgb: np.ndarray) -> tuple[int, int, int]:
    """Background colour = median of the four corner patches."""
    n = max(2, min(rgb.shape[0], rgb.shape[1]) // 100)
    patches = [rgb[:n, :n], rgb[:n, -n:], rgb[-n:, :n], rgb[-n:, -n:]]
    return tuple(int(v) for v in np.median(np.concatenate([p.reshape(-1, 3) for p in patches]), axis=0))


def key_to_alpha(rgb: np.ndarray, key: tuple[int, int, int], low: float = 40.0,
                 high: float = 110.0) -> np.ndarray:
    """RGBA from a flat-background image: soft alpha by colour distance plus edge de-spill."""
    pixels = rgb.astype(np.float32)
    key_array = np.array(key, dtype=np.float32)
    distance = np.sqrt(np.square(pixels - key_array).sum(axis=2))
    alpha = np.clip((distance - low) / max(1e-6, high - low), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    a3 = alpha[..., None]
    # Un-mix the background colour from partially transparent edge pixels (removes the green fringe).
    colour = np.where(a3 > 0.02, (pixels - (1.0 - a3) * key_array) / np.maximum(a3, 0.02), pixels)
    colour = np.clip(colour, 0, 255)
    # Edge spill suppression: within a few pixels of transparency, remove any excess of the key
    # colour's dominant channel(s) over the others. Interior colours (e.g. green clothes) are untouched.
    transparent = Image.fromarray(((alpha < 0.02) * 255).astype(np.uint8))
    zone = (np.asarray(transparent.filter(ImageFilter.MaxFilter(7))) > 0) & (alpha >= 0.02)
    dominant = [c for c in range(3) if key[c] >= 0.7 * max(key)]
    others = [c for c in range(3) if c not in dominant]
    if dominant and others and max(key) > 0:
        excess = colour[..., dominant].min(axis=2) - colour[..., others].max(axis=2)
        excess = np.where(zone & (excess > 0), excess, 0.0)
        for channel in dominant:
            colour[..., channel] -= excess
    out = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
    out[..., :3] = np.clip(colour, 0, 255).astype(np.uint8)
    out[..., 3] = (alpha * 255).astype(np.uint8)
    return out


def load_layer(path: Path, key: tuple[int, int, int] | None, low: float, high: float) -> Image.Image:
    image = Image.open(path)
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    if alpha.min() < 250:  # already has real transparency
        return rgba
    rgb = np.asarray(rgba.convert("RGB"))
    return Image.fromarray(key_to_alpha(rgb, key or detect_key(rgb), low, high), "RGBA")


def to_artboard(image: Image.Image, canvas: tuple[int, int]) -> Image.Image:
    """Pad (centred, transparent) to the canvas aspect ratio, then resize without edge fringes."""
    cw, ch = canvas
    aspect = cw / ch
    width, height = image.size
    if width / height < aspect - 1e-6:
        target = (max(width, round(height * aspect)), height)
    elif width / height > aspect + 1e-6:
        target = (width, max(height, round(width / aspect)))
    else:
        target = image.size
    if target != image.size:
        board = Image.new("RGBA", target, (0, 0, 0, 0))
        board.paste(image, ((target[0] - width) // 2, (target[1] - height) // 2))
        image = board
    if image.size != canvas:
        image = image.convert("RGBa").resize(canvas, Image.Resampling.LANCZOS).convert("RGBA")
    return image


def split_halves(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Left half (image-left) and right half of a two-sided sheet, each on a full artboard."""
    half = image.width // 2
    left = Image.new("RGBA", image.size, (0, 0, 0, 0))
    right = Image.new("RGBA", image.size, (0, 0, 0, 0))
    left.paste(image.crop((0, 0, half, image.height)), (0, 0))
    right.paste(image.crop((half, 0, image.width, image.height)), (half, 0))
    return left, right


def bbox_of(image: Image.Image) -> tuple[int, int, int, int] | None:
    return image.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox()


def shifted(image: Image.Image, dx: int, dy: int) -> Image.Image:
    out = Image.new("RGBA", image.size, (0, 0, 0, 0))
    out.paste(image, (dx, dy))
    return out


def align_face(layers: dict[str, Image.Image]) -> list[str]:
    """Snap small face parts to shared anchors (generators drift a few pixels per image)."""
    notes: list[str] = []

    def centre(image: Image.Image) -> tuple[float, float] | None:
        box = bbox_of(image)
        return None if box is None else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    mouths = {n: centre(i) for n, i in layers.items() if n.startswith("mouth_")}
    mouths = {n: c for n, c in mouths.items() if c}
    if len(mouths) >= 2:
        anchor = (float(np.median([c[0] for c in mouths.values()])), float(np.median([c[1] for c in mouths.values()])))
        for name, c in mouths.items():
            dx, dy = round(anchor[0] - c[0]), round(anchor[1] - c[1])
            if dx or dy:
                layers[name] = shifted(layers[name], dx, dy)
                notes.append(f"{name}: centred on the shared mouth anchor ({dx:+d}, {dy:+d} px)")
    eyes = centre(layers["eyes_open"]) if "eyes_open" in layers else None
    if eyes:
        follow = ["pupils", "eyes_closed", "eyes_half"] + [f"eyes_{e}" for e in EXPRESSIONS]
        for name in follow:
            c = centre(layers[name]) if name in layers else None
            if c:
                dx, dy = round(eyes[0] - c[0]), round(eyes[1] - c[1])
                if dx or dy:
                    layers[name] = shifted(layers[name], dx, dy)
                    notes.append(f"{name}: centred on eyes_open ({dx:+d}, {dy:+d} px)")
    brow = centre(layers["eyebrows_neutral"]) if "eyebrows_neutral" in layers else None
    if brow:
        for name in [n for n in layers if n.startswith("eyebrows_") and n != "eyebrows_neutral"]:
            c = centre(layers[name])
            if c and round(brow[0] - c[0]):
                layers[name] = shifted(layers[name], round(brow[0] - c[0]), 0)
                notes.append(f"{name}: horizontally centred on eyebrows_neutral")
    return notes


def prepare(src: Path, dst: Path, *, canvas: tuple[int, int] = (1024, 768), key: tuple[int, int, int] | None = None,
            low: float = 40.0, high: float = 110.0, align: bool = True,
            mirror_missing: bool = True) -> dict[str, Any]:
    layers: dict[str, Image.Image] = {}
    notes: list[str] = []
    wanted = set(LAYER_NAMES) | set(OPTIONAL_LAYER_NAMES) | set(SPLIT_SHEETS)
    for path in sorted(Path(src).iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"} or path.stem in IGNORED_INPUTS:
            continue
        if path.stem not in wanted:
            notes.append(f"Ignored unrecognised file: {path.name}")
            continue
        board = to_artboard(load_layer(path, key, low, high), canvas)
        if path.stem in SPLIT_SHEETS:
            left_name, right_name = SPLIT_SHEETS[path.stem]
            layers[left_name], layers[right_name] = split_halves(board)
            notes.append(f"{path.name}: split into {left_name} / {right_name}")
        else:
            layers[path.stem] = board
    if mirror_missing:
        for part in [f"arm_{{}}_{p}" for p in ("upper", "lower")] + [f"hand_{{}}_{p}" for p in HAND_POSES]:
            left, right = part.format("L"), part.format("R")
            if right in layers and left not in layers:
                layers[left] = ImageOps.mirror(layers[right]); notes.append(f"{left}: mirrored from {right}")
            elif left in layers and right not in layers:
                layers[right] = ImageOps.mirror(layers[left]); notes.append(f"{right}: mirrored from {left}")
    if align:
        notes += align_face(layers)
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name, image in layers.items():
        image.save(dst / f"{name}.png")
    arms = any(n.startswith("arm_") and n.endswith("_upper") for n in layers)
    required = [n for n in LAYER_NAMES if not (arms and n in LEGACY_HAND_LAYERS)]
    missing = [n for n in required if n not in layers]
    warnings = [f"{n}: touches the artboard edge; raised arms or hair may be clipped"
                for n, image in layers.items() if n not in EDGE_WARN_EXEMPT and _touches_edge(image)]
    for side in "LR":
        warnings += _reach_warning(layers, side)
    previews = []
    if layers:
        rig = CharacterRig(dst)
        for label, kwargs in (("idle", {}), ("wave", {"gesture": "wave", "gesture_time": 1.0})):
            preview = Image.new("RGBA", rig.canvas_size, (60, 70, 100, 255))
            preview.alpha_composite(rig.render(1.0, **kwargs))
            path = dst / f"_preview_{label}.png"
            preview.convert("RGB").save(path)
            previews.append(str(path))
    return {"written": sorted(layers), "missing_required": missing, "warnings": warnings,
            "notes": notes, "previews": previews}


def _touches_edge(image: Image.Image) -> bool:
    alpha = np.asarray(image.getchannel("A"))
    return bool((alpha[0] > 24).any() or (alpha[:, 0] > 24).any() or (alpha[:, -1] > 24).any())


def _reach_warning(layers: dict[str, Image.Image], side: str) -> list[str]:
    upper, lower = layers.get(f"arm_{side}_upper"), layers.get(f"arm_{side}_lower")
    if upper is None or lower is None:
        return []
    shoulder, elbow = auto_pivot(upper), auto_pivot(lower)
    box_low, box_up = bbox_of(lower), bbox_of(upper)
    if not (shoulder and elbow and box_low and box_up):
        return []
    reach = (elbow[1] - shoulder[1]) + (box_low[3] - elbow[1])
    margin = min(shoulder[0], upper.width - shoulder[0])
    if reach > margin:
        return [f"arm_{side}: fully extended it reaches {reach:.0f}px sideways but the artboard leaves only "
                f"{margin:.0f}px; wave/point gestures will be clipped (use a wider artboard or shorter gestures)"]
    return []


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Prepare image-generator output as rig layers.")
    p.add_argument("src", type=Path, help="Folder with generated images named after the layers")
    p.add_argument("dst", type=Path, help="Output character folder, e.g. assets/characters/char_1")
    p.add_argument("--key", default="auto", help="Background colour: 'auto' (corners) or hex like #00FF00")
    p.add_argument("--canvas", default="1024x768", help="Final artboard WxH (wider than tall leaves room for raised arms)")
    p.add_argument("--tolerance", type=float, nargs=2, default=(40.0, 110.0), metavar=("LOW", "HIGH"),
                   help="Colour distance fully removed / fully kept")
    p.add_argument("--no-align", action="store_true", help="Do not centre small face parts")
    p.add_argument("--no-mirror", action="store_true", help="Do not mirror a missing arm/hand side")
    args = p.parse_args(argv)
    try:
        canvas = tuple(int(v) for v in args.canvas.lower().split("x"))
        report = prepare(args.src, args.dst, canvas=canvas, key=parse_key(args.key), low=args.tolerance[0],
                         high=args.tolerance[1], align=not args.no_align, mirror_missing=not args.no_mirror)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {len(report['written'])} layers to {args.dst}")
    for line in report["notes"]:
        print("  -", line)
    for line in report["warnings"]:
        print("WARNING:", line)
    if report["missing_required"]:
        print("MISSING required layers:", ", ".join(report["missing_required"]))
    for path in report["previews"]:
        print("Preview:", path)
    return 1 if report["missing_required"] else 0


if __name__ == "__main__":
    sys.exit(main())
