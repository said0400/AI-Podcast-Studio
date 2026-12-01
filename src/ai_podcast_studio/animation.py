"""Layered 2D character rig with hierarchical arms, hair follow-through and expressions.

Required core layers are the original 22 PNG names. Everything else is optional and
silently skipped when absent, so older art keeps working. All layers share one
artboard (default 512x768).

Optional layers
  neck, hair_back, hair_front, accessory_front, eyes_half
  eyes_<expr>, eyebrows_<expr>        expr: happy angry sad surprised thinking
  arm_{L,R}_{upper,lower}             arms drawn hanging straight down (L/R = image side)
  hand_{L,R}_{relaxed,open,point,fist} hands drawn hanging down at the wrist

Rotation joints (shoulder, elbow, wrist) are found automatically from each layer's
top edge, or given in an optional ``rig.json`` next to the PNGs:
  {"pivots": {"arm_R_upper": [x, y], "head": [x, y], "hair": [x, y]}}
"""
from __future__ import annotations

import json
import math
import re
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

LAYER_NAMES = ["body", "head", "eyes_open", "eyes_closed", "pupils",
               "eyebrows_neutral", "eyebrows_happy", "eyebrows_angry", "eyebrows_sad",
               "mouth_A", "mouth_B", "mouth_C", "mouth_D", "mouth_E", "mouth_F",
               "mouth_G", "mouth_H", "mouth_X", "hand_idle", "hand_point", "hand_think", "hand_wave"]
EXPRESSIONS = ("happy", "angry", "sad", "surprised", "thinking")
HAND_POSES = ("relaxed", "open", "point", "fist")
OPTIONAL_LAYER_NAMES = (
    ["neck", "hair_back", "hair_front", "accessory_front", "eyes_half", "eyebrows_surprised", "eyebrows_thinking"]
    + [f"eyes_{e}" for e in EXPRESSIONS]
    + [f"arm_{s}_{p}" for s in "LR" for p in ("upper", "lower")]
    + [f"hand_{s}_{p}" for s in "LR" for p in HAND_POSES])
LEGACY_HAND_LAYERS = {"hand_idle", "hand_point", "hand_think", "hand_wave"}
_DYNAMIC_LAYER = re.compile(r"(hand_[LR]_.+|mouth_rest_.+|eyebrows_.+|eyes_.+|hair_.+)$")


def discover_layer_names(directory: Path) -> list[str]:
    """Known layer names plus any extra PNG matching a supported family (extra hand poses, rest mouths...)."""
    names = list(LAYER_NAMES) + list(OPTIONAL_LAYER_NAMES)
    for path in sorted(Path(directory).glob("*.png")):
        if path.stem not in names and not path.stem.startswith("_") and _DYNAMIC_LAYER.match(path.stem):
            names.append(path.stem)
    return names

# Gesture targets in degrees, "outward-positive" (the rig flips the sign per side).
GESTURES: dict[str, dict[str, Any]] = {
    "wave": {"shoulder": 95.0, "elbow": 75.0, "pose": ("wave", "open", "show_1", "relaxed"), "wrist": 18.0, "hz": 2.6},
    "point": {"shoulder": 75.0, "elbow": 10.0, "pose": ("point", "relaxed")},
    "think": {"shoulder": -18.0, "elbow": -115.0, "pose": ("fist", "pen", "relaxed")},
    "explain": {"shoulder": 35.0, "elbow": 55.0, "pose": ("show_1", "open", "show_2", "relaxed"),
                "osc_shoulder": 5.0, "osc_elbow": 14.0, "hz": 1.4},
    "thumbs_up": {"shoulder": 30.0, "elbow": 75.0, "pose": ("thumbs_up", "fist", "relaxed")},
}
HOLD_GESTURE = {"shoulder": 22.0, "elbow": 80.0}   # any other hand pose name (pen, notepad, letter...) is held in front


def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def rotation_matrix(angle_degrees: float, pivot: tuple[float, float]) -> np.ndarray:
    """3x3 forward matrix in image coordinates. Positive angle = clockwise on screen."""
    theta = math.radians(angle_degrees)
    a, b = math.cos(theta), math.sin(theta)
    cx, cy = pivot
    return np.array([[a, -b, cx - a * cx + b * cy], [b, a, cy - b * cx - a * cy], [0.0, 0.0, 1.0]])


def translation_matrix(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def auto_pivot(image: Image.Image, cap_fraction: float = 0.5) -> tuple[float, float] | None:
    """Joint position from a part drawn hanging down: centre of its top edge cap."""
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.nonzero(alpha > 16)
    if ys.size == 0:
        return None
    top, bottom = int(ys.min()), int(ys.max())
    band = ys < top + max(2, int(0.06 * (bottom - top + 1)))
    width = float(xs[band].max() - xs[band].min() + 1)
    return float(xs[band].mean()), top + cap_fraction * width


class _Part:
    """A layer cropped to its opaque bounding box so small parts transform cheaply."""

    def __init__(self, image: Image.Image) -> None:
        self.bbox = image.getchannel("A").point(lambda v: 255 if v > 0 else 0).getbbox()
        self.crop = image.crop(self.bbox).convert("RGBa") if self.bbox else None

    def render(self, matrix: np.ndarray, canvas: tuple[int, int]) -> tuple[Image.Image, tuple[int, int]] | None:
        if self.crop is None or self.bbox is None:
            return None
        left, top, right, bottom = self.bbox
        corners = matrix @ np.array([[left, right, left, right], [top, top, bottom, bottom], [1, 1, 1, 1]], float)
        out_l = max(0, int(math.floor(corners[0].min())) - 2)
        out_t = max(0, int(math.floor(corners[1].min())) - 2)
        out_r = min(canvas[0], int(math.ceil(corners[0].max())) + 2)
        out_b = min(canvas[1], int(math.ceil(corners[1].max())) + 2)
        if out_r <= out_l or out_b <= out_t:
            return None
        inverse = np.linalg.inv(matrix)
        origin = inverse @ np.array([out_l, out_t, 1.0])
        coeffs = (inverse[0, 0], inverse[0, 1], origin[0] - left,
                  inverse[1, 0], inverse[1, 1], origin[1] - top)
        moved = self.crop.transform((out_r - out_l, out_b - out_t), Image.Transform.AFFINE, coeffs,
                                    resample=Image.Resampling.BILINEAR)
        return moved.convert("RGBA"), (out_l, out_t)


class CharacterRig:
    """Load a transparent PNG layer set and compose one animated character frame."""
    def __init__(self, asset_dir: Path, *, canvas_size: tuple[int, int] | None = None,
                 render_height: int | None = None) -> None:
        """``canvas_size`` defaults to the size of the first PNG found (512x768 if none);
        ``render_height`` pre-scales all layers once so frames are produced at output size."""
        self.asset_dir = Path(asset_dir)
        self.layers: dict[str, Image.Image] = {}
        self.warnings: list[str] = []
        names = discover_layer_names(self.asset_dir)
        if canvas_size is None:
            canvas_size = (512, 768)
            for name in names:
                candidate = self.asset_dir / f"{name}.png"
                if candidate.is_file():
                    try:
                        with Image.open(candidate) as probe:
                            canvas_size = probe.size
                    except OSError:
                        continue
                    break
        self.source_size = canvas_size
        self.canvas_size = canvas_size
        # Per-character phase so several characters never blink or sway in unison.
        seed = zlib.crc32(self.asset_dir.name.encode("utf-8"))
        self._phase = (seed % 1000) / 1000.0 * 2.0 * math.pi
        self._blink_offset = (seed % 1000) / 1000.0 * 4.7
        self._scale = 1.0
        if render_height and int(render_height) != canvas_size[1]:
            self._scale = int(render_height) / canvas_size[1]
            self.canvas_size = (max(2, round(canvas_size[0] * self._scale)), int(render_height))
        jointed_arms = any((self.asset_dir / f"arm_{side}_upper.png").is_file() for side in "LR")
        self.layers = self._load_dir(self.asset_dir, names, canvas_size, jointed_arms)
        self._unit = self.canvas_size[1] / 768.0  # pixel amplitudes below are specified for a 768 px tall artboard
        if "body" not in self.layers and "head" not in self.layers:
            self.warnings.append("No body/head artwork found; rendering a safe placeholder silhouette.")
        self._has_arms = any(f"arm_{s}_upper" in self.layers for s in "LR")
        self._pivots = self._load_pivots()
        self._parts = self._parts_for(self.layers)
        # Optional head views (e.g. three-quarter turns) in views/<name>/, facing values in rig.json.
        self._views = {"frontal": (self.layers, self._parts)}
        self._facing = {"frontal": 0.0}
        self._view_name = "frontal"
        for view, facing in self._view_config.items():
            folder = self.asset_dir / "views" / view
            if folder.is_dir():
                view_layers = self._load_dir(folder, names, canvas_size, True, report=False)
                if view_layers:
                    self._views[view] = (view_layers, self._parts_for(view_layers))
                    self._facing[view] = float(facing)
        self._expr = "neutral"
        self._prev_expr: str | None = None
        self._expr_t0 = -1e9

    # ---- setup helpers -------------------------------------------------
    def _load_dir(self, directory: Path, names: list[str], source_size: tuple[int, int],
                  jointed_arms: bool, report: bool = True) -> dict[str, Image.Image]:
        layers: dict[str, Image.Image] = {}
        for name in names:
            path = directory / f"{name}.png"
            # One-piece hand poses are only needed when there are no jointed arms.
            required = report and name in LAYER_NAMES and not (jointed_arms and name in LEGACY_HAND_LAYERS)
            if not path.exists():
                if required:
                    self.warnings.append(f"Missing optional layer: {path}")
                continue
            try:
                image = Image.open(path).convert("RGBA")
                if image.size != source_size:
                    raise ValueError(f"expected {source_size}, got {image.size}")
                if self.canvas_size != source_size:  # pre-scale to output size as each layer loads
                    image = image.resize(self.canvas_size, Image.Resampling.LANCZOS)
                layers[name] = image
            except (OSError, ValueError) as exc:
                self.warnings.append(f"Ignored invalid layer {path}: {exc}")
        return layers

    @staticmethod
    def _parts_for(layers: dict[str, Image.Image]) -> dict[str, "_Part"]:
        return {name: _Part(image) for name, image in layers.items()
                if name.startswith(("arm_", "hair_")) or (name.startswith("hand_") and name not in LEGACY_HAND_LAYERS)}

    def _load_pivots(self) -> dict[str, tuple[float, float]]:
        pivots: dict[str, tuple[float, float]] = {}
        self._view_config: dict[str, float] = {}
        for name, image in self.layers.items():
            if name.startswith("arm_") or name.startswith("hand_") and name not in LEGACY_HAND_LAYERS:
                pivot = auto_pivot(image, 0.25 if name.startswith("hand_") else 0.5)
                if pivot:
                    pivots[name] = pivot
        config = self.asset_dir / "rig.json"
        if config.is_file():
            try:
                data = json.loads(config.read_text(encoding="utf-8"))
                for key, value in data.get("pivots", {}).items():
                    pivots[str(key)] = (float(value[0]) * self._scale, float(value[1]) * self._scale)
                self._view_config = {str(k): float(v) for k, v in data.get("views", {}).items()}
            except (OSError, ValueError, TypeError, IndexError, AttributeError) as exc:
                self.warnings.append(f"Ignored invalid rig.json: {exc}")
        return pivots

    @staticmethod
    def _move(image: Image.Image, dx: int, dy: int) -> Image.Image:
        moved = Image.new("RGBA", image.size, (0, 0, 0, 0))
        dst_x, dst_y = max(0, dx), max(0, dy)
        src_x, src_y = max(0, -dx), max(0, -dy)
        copy_width = min(image.width - src_x, image.width - dst_x)
        copy_height = min(image.height - src_y, image.height - dst_y)
        if copy_width > 0 and copy_height > 0:
            crop = image.crop((src_x, src_y, src_x + copy_width, src_y + copy_height))
            moved.alpha_composite(crop, (dst_x, dst_y))
        return moved

    @staticmethod
    def _transform(image: Image.Image, angle_degrees: float, dx: float, dy: float,
                   pivot: tuple[float, float]) -> Image.Image:
        """Rotate about a pivot and translate with sub-pixel precision (premultiplied alpha).

        Only the opaque bounding box is resampled, which keeps full-body transforms cheap.
        """
        matrix = translation_matrix(dx, dy) @ rotation_matrix(angle_degrees, pivot)
        moved = Image.new("RGBA", image.size, (0, 0, 0, 0))
        rendered = _Part(image).render(matrix, image.size)
        if rendered:
            moved.paste(rendered[0], rendered[1])
        return moved

    @staticmethod
    def _faded(image: Image.Image, factor: float) -> Image.Image:
        faded = image.copy()
        faded.putalpha(image.getchannel("A").point(lambda v: int(v * factor)))
        return faded

    def _paste_part(self, target: Image.Image, name: str, matrix: np.ndarray,
                    parts: dict[str, "_Part"] | None = None) -> None:
        part = (self._parts if parts is None else parts).get(name)
        rendered = part.render(matrix, self.canvas_size) if part else None
        if rendered:
            target.alpha_composite(rendered[0], rendered[1])

    # ---- animation pieces ---------------------------------------------
    def _arm_pose(self, side: str, t: float, energy: float, gesture: str | None, g_time: float,
                  g_duration: float, g_arm: str) -> tuple[float, float, float, str]:
        """Shoulder, elbow, wrist angles (screen-clockwise degrees) and hand pose for one arm."""
        sign = 1.0 if side == "L" else -1.0  # outward raise is clockwise on the left, counter-clockwise on the right
        phase = self._phase + (0.0 if side == "L" else 1.7)
        shoulder = 1.2 * math.sin(t * 0.8 + phase) + 0.6
        elbow = 2.0 * math.sin(t * 1.1 + phase + 0.8) + 1.0
        wrist, pose = 0.0, "relaxed"
        beat = _smooth((energy - 0.2) / 0.6)
        if beat > 0:  # talking-hands beat gestures follow the voice energy
            shoulder += beat * (5.0 + 4.0 * math.sin(t * 2.7 + phase))
            elbow += beat * (8.0 + 6.0 * math.sin(t * 3.9 + phase + 1.0))
            pose = ("open", "show_1")
        spec = GESTURES.get(gesture or "")
        if spec is None and gesture and any(f"hand_{s}_{gesture}" in self._parts for s in "LR"):
            spec = {**HOLD_GESTURE, "pose": gesture}       # e.g. "pen", "notepad": raise the forearm and hold the prop
        if spec and (g_arm == "both" or (g_arm == "left" and side == "L") or (g_arm == "right" and side == "R")):
            rise = max(1e-3, min(0.4, g_duration / 2.0))
            env = _smooth(g_time / rise) * _smooth((g_duration - g_time) / rise)
            hz = float(spec.get("hz", 0.0))
            wave = math.sin(2 * math.pi * hz * g_time)
            shoulder = (1 - env) * shoulder + env * (spec["shoulder"] + spec.get("osc_shoulder", 0.0) * wave)
            elbow = (1 - env) * elbow + env * (spec["elbow"] + spec.get("osc_elbow", 0.0) * math.sin(2 * math.pi * hz * g_time + 0.5))
            wrist = env * spec.get("wrist", 0.0) * wave
            if env > 0.5:
                pose = spec["pose"]
        return sign * shoulder, sign * elbow, sign * wrist, pose

    def _hand_name(self, side: str, pose) -> str | None:
        wanted = [pose] if isinstance(pose, str) else list(pose)
        for candidate in wanted + ["relaxed", "open", "point", "fist"]:
            if f"hand_{side}_{candidate}" in self._parts:
                return f"hand_{side}_{candidate}"
        for name in sorted(self._parts):
            if name.startswith(f"hand_{side}_"):
                return name
        return None

    def _draw_arms(self, frame: Image.Image, t: float, bob: float, energy: float, gesture: str | None,
                   g_time: float, g_duration: float, g_arm: str) -> None:
        lift = translation_matrix(0.0, round(bob))
        for side in "LR":
            upper, lower = f"arm_{side}_upper", f"arm_{side}_lower"
            if upper not in self._parts or upper not in self._pivots:
                continue
            shoulder_a, elbow_a, wrist_a, pose = self._arm_pose(side, t, energy, gesture, g_time, g_duration, g_arm)
            has_lower = lower in self._parts and lower in self._pivots
            if not has_lower:  # one-piece arm: fold half of the elbow bend into the shoulder
                shoulder_a += 0.5 * elbow_a
            chain = lift @ rotation_matrix(shoulder_a, self._pivots[upper])
            self._paste_part(frame, upper, chain)
            if has_lower:
                chain = chain @ rotation_matrix(elbow_a, self._pivots[lower])
                self._paste_part(frame, lower, chain)
            hand = self._hand_name(side, pose)
            if hand and hand in self._pivots:
                self._paste_part(frame, hand, chain @ rotation_matrix(wrist_a, self._pivots[hand]))

    def render(self, matrix: np.ndarray, canvas: tuple[int, int]) -> tuple[Image.Image, tuple[int, int]] | None:
        if self.crop is None or self.bbox is None:
            return None
        left, top, right, bottom = self.bbox
        corners = matrix @ np.array([[left, right, left, right], [top, top, bottom, bottom], [1, 1, 1, 1]], float)
        out_l = max(0, int(math.floor(corners[0].min())) - 2)
        out_t = max(0, int(math.floor(corners[1].min())) - 2)
        out_r = min(canvas[0], int(math.ceil(corners[0].max())) + 2)
        out_b = min(canvas[1], int(math.ceil(corners[1].max())) + 2)
        if out_r <= out_l or out_b <= out_t:
            return None
        inverse = np.linalg.inv(matrix)
        origin = inverse @ np.array([out_l, out_t, 1.0])
        coeffs = (inverse[0, 0], inverse[0, 1], origin[0] - left,
                  inverse[1, 0], inverse[1, 1], origin[1] - top)
        moved = self.crop.transform((out_r - out_l, out_b - out_t), Image.Transform.AFFINE, coeffs,
                                    resample=Image.Resampling.BILINEAR)
        return moved.convert("RGBA"), (out_l, out_t)


class CharacterRig:
    """Load a transparent PNG layer set and compose one animated character frame."""
    def __init__(self, asset_dir: Path, *, canvas_size: tuple[int, int] | None = None,
                 render_height: int | None = None) -> None:
        """``canvas_size`` defaults to the size of the first PNG found (512x768 if none);
        ``render_height`` pre-scales all layers once so frames are produced at output size."""
        self.asset_dir = Path(asset_dir)
        self.layers: dict[str, Image.Image] = {}
        self.warnings: list[str] = []
        names = discover_layer_names(self.asset_dir)
        if canvas_size is None:
            canvas_size = (512, 768)
            for name in names:
                candidate = self.asset_dir / f"{name}.png"
                if candidate.is_file():
                    try:
                        with Image.open(candidate) as probe:
                            canvas_size = probe.size
                    except OSError:
                        continue
                    break
        self.source_size = canvas_size
        self.canvas_size = canvas_size
        # Per-character phase so several characters never blink or sway in unison.
        seed = zlib.crc32(self.asset_dir.name.encode("utf-8"))
        self._phase = (seed % 1000) / 1000.0 * 2.0 * math.pi
        self._blink_offset = (seed % 1000) / 1000.0 * 4.7
        self._scale = 1.0
        if render_height and int(render_height) != canvas_size[1]:
            self._scale = int(render_height) / canvas_size[1]
            self.canvas_size = (max(2, round(canvas_size[0] * self._scale)), int(render_height))
        jointed_arms = any((self.asset_dir / f"arm_{side}_upper.png").is_file() for side in "LR")
        self.layers = self._load_dir(self.asset_dir, names, canvas_size, jointed_arms)
        self._unit = self.canvas_size[1] / 768.0  # pixel amplitudes below are specified for a 768 px tall artboard
        if "body" not in self.layers and "head" not in self.layers:
            self.warnings.append("No body/head artwork found; rendering a safe placeholder silhouette.")
        self._has_arms = any(f"arm_{s}_upper" in self.layers for s in "LR")
        self._pivots = self._load_pivots()
        self._parts = self._parts_for(self.layers)
        # Optional head views (e.g. three-quarter turns) in views/<name>/, facing values in rig.json.
        self._views = {"frontal": (self.layers, self._parts)}
        self._facing = {"frontal": 0.0}
        self._view_name = "frontal"
        for view, facing in self._view_config.items():
            folder = self.asset_dir / "views" / view
            if folder.is_dir():
                view_layers = self._load_dir(folder, names, canvas_size, True, report=False)
                if view_layers:
                    self._views[view] = (view_layers, self._parts_for(view_layers))
                    self._facing[view] = float(facing)
        self._expr = "neutral"
        self._prev_expr: str | None = None
        self._expr_t0 = -1e9

    # ---- setup helpers -------------------------------------------------
    def _load_dir(self, directory: Path, names: list[str], source_size: tuple[int, int],
                  jointed_arms: bool, report: bool = True) -> dict[str, Image.Image]:
        layers: dict[str, Image.Image] = {}
        for name in names:
            path = directory / f"{name}.png"
            # One-piece hand poses are only needed when there are no jointed arms.
            required = report and name in LAYER_NAMES and not (jointed_arms and name in LEGACY_HAND_LAYERS)
            if not path.exists():
                if required:
                    self.warnings.append(f"Missing optional layer: {path}")
                continue
            try:
                image = Image.open(path).convert("RGBA")
                if image.size != source_size:
                    raise ValueError(f"expected {source_size}, got {image.size}")
                if self.canvas_size != source_size:  # pre-scale to output size as each layer loads
                    image = image.resize(self.canvas_size, Image.Resampling.LANCZOS)
                layers[name] = image
            except (OSError, ValueError) as exc:
                self.warnings.append(f"Ignored invalid layer {path}: {exc}")
        return layers

    @staticmethod
    def _parts_for(layers: dict[str, Image.Image]) -> dict[str, "_Part"]:
        return {name: _Part(image) for name, image in layers.items()
                if name.startswith(("arm_", "hair_")) or (name.startswith("hand_") and name not in LEGACY_HAND_LAYERS)}

    def _load_pivots(self) -> dict[str, tuple[float, float]]:
        pivots: dict[str, tuple[float, float]] = {}
        self._view_config: dict[str, float] = {}
        for name, image in self.layers.items():
            if name.startswith("arm_") or name.startswith("hand_") and name not in LEGACY_HAND_LAYERS:
                pivot = auto_pivot(image, 0.25 if name.startswith("hand_") else 0.5)
                if pivot:
                    pivots[name] = pivot
        config = self.asset_dir / "rig.json"
        if config.is_file():
            try:
                data = json.loads(config.read_text(encoding="utf-8"))
                for key, value in data.get("pivots", {}).items():
                    pivots[str(key)] = (float(value[0]) * self._scale, float(value[1]) * self._scale)
                self._view_config = {str(k): float(v) for k, v in data.get("views", {}).items()}
            except (OSError, ValueError, TypeError, IndexError, AttributeError) as exc:
                self.warnings.append(f"Ignored invalid rig.json: {exc}")
        return pivots

    @staticmethod
    def _move(image: Image.Image, dx: int, dy: int) -> Image.Image:
        moved = Image.new("RGBA", image.size, (0, 0, 0, 0))
        dst_x, dst_y = max(0, dx), max(0, dy)
        src_x, src_y = max(0, -dx), max(0, -dy)
        copy_width = min(image.width - src_x, image.width - dst_x)
        copy_height = min(image.height - src_y, image.height - dst_y)
        if copy_width > 0 and copy_height > 0:
            crop = image.crop((src_x, src_y, src_x + copy_width, src_y + copy_height))
            moved.alpha_composite(crop, (dst_x, dst_y))
        return moved

    @staticmethod
    def _transform(image: Image.Image, angle_degrees: float, dx: float, dy: float,
                   pivot: tuple[float, float]) -> Image.Image:
        """Rotate about a pivot and translate with sub-pixel precision (premultiplied alpha).

        Only the opaque bounding box is resampled, which keeps full-body transforms cheap.
        """
        matrix = translation_matrix(dx, dy) @ rotation_matrix(angle_degrees, pivot)
        moved = Image.new("RGBA", image.size, (0, 0, 0, 0))
        rendered = _Part(image).render(matrix, image.size)
        if rendered:
            moved.paste(rendered[0], rendered[1])
        return moved

    @staticmethod
    def _faded(image: Image.Image, factor: float) -> Image.Image:
        faded = image.copy()
        faded.putalpha(image.getchannel("A").point(lambda v: int(v * factor)))
        return faded

    def _paste_part(self, target: Image.Image, name: str, matrix: np.ndarray,
                    parts: dict[str, "_Part"] | None = None) -> None:
        part = (self._parts if parts is None else parts).get(name)
        rendered = part.render(matrix, self.canvas_size) if part else None
        if rendered:
            target.alpha_composite(rendered[0], rendered[1])

    # ---- animation pieces ---------------------------------------------
    def _arm_pose(self, side: str, t: float, energy: float, gesture: str | None, g_time: float,
                  g_duration: float, g_arm: str) -> tuple[float, float, float, str]:
        """Shoulder, elbow, wrist angles (screen-clockwise degrees) and hand pose for one arm."""
        sign = 1.0 if side == "L" else -1.0  # outward raise is clockwise on the left, counter-clockwise on the right
        phase = self._phase + (0.0 if side == "L" else 1.7)
        shoulder = 1.2 * math.sin(t * 0.8 + phase) + 0.6
        elbow = 2.0 * math.sin(t * 1.1 + phase + 0.8) + 1.0
        wrist, pose = 0.0, "relaxed"
        beat = _smooth((energy - 0.2) / 0.6)
        if beat > 0:  # talking-hands beat gestures follow the voice energy
            shoulder += beat * (5.0 + 4.0 * math.sin(t * 2.7 + phase))
            elbow += beat * (8.0 + 6.0 * math.sin(t * 3.9 + phase + 1.0))
            pose = ("open", "show_1")
        spec = GESTURES.get(gesture or "")
        if spec is None and gesture and any(f"hand_{s}_{gesture}" in self._parts for s in "LR"):
            spec = {**HOLD_GESTURE, "pose": gesture}       # e.g. "pen", "notepad": raise the forearm and hold the prop
        if spec and (g_arm == "both" or (g_arm == "left" and side == "L") or (g_arm == "right" and side == "R")):
            rise = max(1e-3, min(0.4, g_duration / 2.0))
            env = _smooth(g_time / rise) * _smooth((g_duration - g_time) / rise)
            hz = float(spec.get("hz", 0.0))
            wave = math.sin(2 * math.pi * hz * g_time)
            shoulder = (1 - env) * shoulder + env * (spec["shoulder"] + spec.get("osc_shoulder", 0.0) * wave)
            elbow = (1 - env) * elbow + env * (spec["elbow"] + spec.get("osc_elbow", 0.0) * math.sin(2 * math.pi * hz * g_time + 0.5))
            wrist = env * spec.get("wrist", 0.0) * wave
            if env > 0.5:
                pose = spec["pose"]
        return sign * shoulder, sign * elbow, sign * wrist, pose

    def _hand_name(self, side: str, pose) -> str | None:
        wanted = [pose] if isinstance(pose, str) else list(pose)
        for candidate in wanted + ["relaxed", "open", "point", "fist"]:
            if f"hand_{side}_{candidate}" in self._parts:
                return f"hand_{side}_{candidate}"
        for name in sorted(self._parts):
            if name.startswith(f"hand_{side}_"):
                return name
        return None

    def _draw_arms(self, frame: Image.Image, t: float, bob: float, energy: float, gesture: str | None,
                   g_time: float, g_duration: float, g_arm: str) -> None:
        lift = translation_matrix(0.0, round(bob))
        for side in "LR":
            upper, lower = f"arm_{side}_upper", f"arm_{side}_lower"
            if upper not in self._parts or upper not in self._pivots:
                continue
            shoulder_a, elbow_a, wrist_a, pose = self._arm_pose(side, t, energy, gesture, g_time, g_duration, g_arm)
            has_lower = lower in self._parts and lower in self._pivots
            if not has_lower:  # one-piece arm: fold half of the elbow bend into the shoulder
                shoulder_a += 0.5 * elbow_a
            chain = lift @ rotation_matrix(shoulder_a, self._pivots[upper])
            self._paste_part(frame, upper, chain)
            if has_lower:
                chain = chain @ rotation_matrix(elbow_a, self._pivots[lower])
                self._paste_part(frame, lower, chain)
            hand = self._hand_name(side, pose)
            if hand and hand in self._pivots:
                self._paste_part(frame, hand, chain @ rotation_matrix(wrist_a, self._pivots[hand]))

    def _face_stack(self, expression: str, blink: str, look: float, emphasis: float, t: float,
                    layers: dict[str, Image.Image] | None = None) -> list[Image.Image]:
        layers = self.layers if layers is None else layers
        stack: list[Image.Image] = []
        if blink == "closed":
            if "eyes_closed" in self.layers:
                stack.append(self.layers["eyes_closed"])
        elif blink == "half" and "eyes_half" in self.layers:
            stack.append(self.layers["eyes_half"])
        else:
            special = self.layers.get(f"eyes_{expression}") if expression in EXPRESSIONS else None
            if special is not None:  # expression eyes carry their own pupils
                stack.append(self._move(special, round(look * 3 * self._unit), 0))
            else:
                if "eyes_open" in self.layers:
                    stack.append(self.layers["eyes_open"])
                if "pupils" in self.layers:
                    drift = 1.5 * math.sin(t * 1.3 + self._phase)
                    stack.append(self._move(self.layers["pupils"], round((look * 7 + drift) * self._unit), 0))
        brow = self.layers.get(f"eyebrows_{expression}") or self.layers.get("eyebrows_neutral")
        if brow is not None:
            stack.append(self._move(brow, 0, -round(5 * emphasis * self._unit)))
        return stack

    def _select_view(self, look: float) -> tuple[dict[str, Image.Image], dict[str, "_Part"]]:
        """Pick the head view (frontal / three-quarter...) closest to the gaze, with hysteresis."""
        if len(self._views) == 1:
            return self._views["frontal"]
        target = look * 0.7
        best = min(self._facing, key=lambda name: abs(self._facing[name] - target))
        current = self._view_name
        if best != current and abs(self._facing[current] - target) > abs(self._facing[best] - target) + 0.15:
            self._view_name = best
        return self._views[self._view_name]

    def render(self, time_seconds: float, *, mouth: str = "X", speaking: bool = False,
               expression: str = "neutral", energy: float = 0.0, look: float = 0.0,
               listening: bool = False, gesture: str | None = None, gesture_time: float = 0.0,
               gesture_duration: float = 2.5, gesture_arm: str = "right") -> Image.Image:
        """Compose a frame with deterministic motion.

        ``energy`` (0..1): how strongly the character talks now (nods, tilt, brow emphasis,
        talking-hands). ``look`` (-1..1): gaze and lean toward the speaker. ``listening`` adds
        slow acknowledging nods. ``gesture`` (wave/point/think/explain) animates the arms for
        ``gesture_duration`` seconds on ``gesture_arm`` (left/right/both).
        """
        w, h = self.canvas_size
        t = float(time_seconds)
        phase = self._phase
        energy = min(1.0, max(0.0, float(energy)))
        look = min(1.0, max(-1.0, float(look)))
        frame = Image.new("RGBA", self.canvas_size, (0, 0, 0, 0))
        u = self._unit
        bob = 2.0 * u * math.sin(t * 2.0 + phase)
        for name in ("body", "neck"):
            layer = self.layers.get(name)
            if layer:
                frame.alpha_composite(self._move(layer, 0, round(bob) if name == "body" else round(bob)))
        if self._has_arms:
            self._draw_arms(frame, t, bob, energy, gesture, gesture_time, gesture_duration, gesture_arm)
        else:  # legacy one-piece hand poses
            hand_name = f"hand_{gesture}" if gesture in {"wave", "point", "think"} and f"hand_{gesture}" in self.layers \
                else "hand_idle"
            if hand_name in self.layers:
                frame.alpha_composite(self.layers[hand_name])

        # --- head group ---
        head = Image.new("RGBA", self.canvas_size, (0, 0, 0, 0))
        L, view_parts = self._select_view(look)
        tilt = 1.0 * math.sin(t * 0.6 + phase) + energy * 1.6 * math.sin(t * 5.7 + phase)
        dy = u * (1.2 * math.sin(t * 1.1 + 2 * phase) + energy * 3.5 * math.sin(t * 12.6 + phase))
        dx = u * (0.8 * math.sin(t * 0.45 + phase) + look * 4.0)
        if listening:
            pulse = max(0.0, math.sin(2 * math.pi * t / 3.8 + phase)) ** 6
            dy += 3.0 * u * pulse
            tilt += -1.5 * look + 0.8 * pulse
        # Hair lags the head (follow-through): it moves opposite to the head's own motion.
        hair_pivot = self._pivots.get("hair", (w * 0.5, h * 0.18))
        hair_matrix = translation_matrix(0.0, -0.45 * dy) @ rotation_matrix(-0.5 * tilt + 0.6 * math.sin(t * 1.7 + phase) * (0.3 + energy), hair_pivot)
        self._paste_part(head, "hair_back", hair_matrix, view_parts)
        if "head" in L:
            head.alpha_composite(L["head"])
        cycle = (t + self._blink_offset) % 4.7
        blink = "open"
        if 0.12 < cycle < 0.24:
            half = "eyes_half" in L and (cycle < 0.15 or cycle > 0.21)
            blink = "half" if half else "closed"
        if expression != self._expr:
            self._prev_expr, self._expr, self._expr_t0 = self._expr, expression, t
        mix = _smooth((t - self._expr_t0) / 0.18)
        emphasis = max(0.0, energy - 0.65) / 0.35
        if mix < 1.0 and self._prev_expr is not None:
            for image in self._face_stack(self._prev_expr, blink, look, emphasis, t, L):
                head.alpha_composite(image)
            for image in self._face_stack(expression, blink, look, emphasis, t, L):
                head.alpha_composite(self._faded(image, mix))
        else:
            for image in self._face_stack(expression, blink, look, emphasis, t, L):
                head.alpha_composite(image)
        shape = str(mouth).upper()
        if shape not in "ABCDEFGHX" or len(shape) != 1:
            shape = "A" if speaking else "X"
        rest = L.get(f"mouth_rest_{expression}") if shape == "X" else None   # e.g. a smile while silent and happy
        mouth_layer = rest if rest is not None else L.get(f"mouth_{shape}")
        if mouth_layer:
            head.alpha_composite(mouth_layer)
        elif speaking:
            ImageDraw.Draw(head).ellipse((w * 0.40, h * 0.49, w * 0.60, h * 0.54), fill=(75, 20, 35, 255))
        self._paste_part(head, "hair_front", hair_matrix, view_parts)
        if "accessory_front" in L:
            head.alpha_composite(L["accessory_front"])
        head = self._transform(head, tilt, dx, dy, self._pivots.get("head", (w * 0.5, h * 0.56)))
        frame.alpha_composite(head)
        if "body" not in self.layers and "head" not in self.layers:
            draw = ImageDraw.Draw(frame)
            draw.ellipse((w * .2, h * .1, w * .8, h * .78), fill=(100, 150, 200, 255), outline=(30, 40, 60, 255), width=5)
        # Whole-body lean toward whoever is speaking, with a slight speech bounce.
        lean = look * 1.3 + energy * 0.5 * math.sin(t * 3.0 + phase)
        if abs(lean) > 0.05:
            frame = self._transform(frame, lean, 0.0, 0.0, (w * 0.5, h - 10.0 * u))
        return frame


def resize_character(frame: Image.Image, target_height: int) -> Image.Image:
    """Resize a character while preserving aspect ratio."""
    if frame.height == target_height:
        return frame
    target_width = max(1, round(frame.width * target_height / frame.height))
    return frame.resize((target_width, target_height), Image.Resampling.LANCZOS)
