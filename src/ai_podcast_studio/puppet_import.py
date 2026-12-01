"""Read Adobe Character Animator ``.puppet`` packages (and their Illustrator ``.ai`` art).

A ``.puppet`` file is a zip archive; the artwork is an Illustrator file whose layers and named
groups are the puppet's rig (head, eyes, mouth visemes, hands...). Illustrator stores the full
native data (including hidden layers) in compressed (zstd or zlib) private blocks of its PDF-compatible
wrapper. This module decodes that data, builds a tree of layers / named groups / flat vector
paths, and rasterises any subtree with PIL. It supports flat fills and strokes (CMYK/gray),
compound paths and groups; gradients, clipping masks, opacity and live effects are not
implemented (this puppet's art uses none of them).

Optional dependencies: ``pip install "ai-podcast-studio[puppet]"`` (pikepdf, zstandard).
"""
from __future__ import annotations

import io
import math
import re
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageChops, ImageDraw


class PuppetError(RuntimeError):
    """The file is not a readable Illustrator/Character Animator package."""


# ---------------------------------------------------------------- data model
@dataclass
class Obj:
    subpaths: list[list[tuple]]     # each subpath: [("m", x, y), ("l", x, y), ("c", x1, y1, x2, y2, x3, y3), ...]
    fill: tuple | None
    stroke: tuple | None
    width: float
    even_odd: bool = False
    opacity: float = 1.0


@dataclass
class Group:
    name: str | None = None
    items: list = field(default_factory=list)       # Obj | Group


@dataclass
class Layer:
    name: str
    visible: bool
    items: list = field(default_factory=list)       # Obj | Group | Layer
    parent: "Layer | None" = None


# ---------------------------------------------------------------- reading
def read_native(path: Path) -> str:
    """Return Illustrator's native PostScript-like text from a .puppet / .ai file."""
    try:
        import pikepdf
        import zstandard
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise PuppetError('Install the optional extra: pip install "ai-podcast-studio[puppet]"') from exc
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            ai_names = [n for n in archive.namelist() if n.lower().endswith(".ai")]
            if not ai_names:
                raise PuppetError("No Illustrator (.ai) artwork found inside the .puppet package")
            data = archive.read(sorted(ai_names, key=lambda n: -archive.getinfo(n).file_size)[0])
    else:
        data = path.read_bytes()
    try:
        pdf = pikepdf.open(io.BytesIO(data))
        private = pdf.pages[0].PieceInfo.Illustrator.Private
        blob = b"".join(private[f"/AIPrivateData{i}"].read_bytes() for i in range(1, int(private.NumBlock) + 1))
    except Exception as exc:
        raise PuppetError(f"Could not read Illustrator private data: {exc}") from exc
    zstd_marker, zlib_marker = b"%AI24_ZStandard_Data", b"%AI12_CompressedData"
    if blob.startswith(zstd_marker):
        try:
            blob = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob[len(zstd_marker):]),
                                                              read_across_frames=True).read()
        except zstandard.ZstdError as exc:
            raise PuppetError(f"Illustrator data could not be decompressed: {exc}") from exc
    elif zlib_marker in blob:  # Illustrator 11-23: plain thumbnail header, then one zlib stream
        try:
            blob = zlib.decompressobj().decompress(blob[blob.index(zlib_marker) + len(zlib_marker):])
        except zlib.error as exc:
            raise PuppetError(f"Illustrator data could not be decompressed: {exc}") from exc
    return blob.decode("latin-1")


_TOKEN = re.compile(r"\((?:\\.|[^\\)])*\)|\[[^\]]*\]|\S+")
_NUMBER = re.compile(r"-?\d*\.?\d+(?:[eE][-+]?\d+)?$")
_PAINT = {"f": (1, 0), "F": (1, 0), "s": (0, 1), "S": (0, 1), "b": (1, 1), "B": (1, 1), "n": (0, 0), "N": (0, 0)}


def decode_name(raw: str) -> str:
    """Illustrator XML ids: ``_x2B_`` is a hex-escaped character; a trailing ``_12_`` is a uniqueness counter."""
    name = re.sub(r"_x([0-9A-Fa-f]{2})_", lambda m: chr(int(m.group(1), 16)), raw)
    return re.sub(r"_\d+_$", "", name)


def parse_gradients(text: str) -> dict[str, tuple[int, list[tuple[float, tuple[float, float, float], float]]]]:
    """Gradient definitions: name -> (0 linear | 1 radial, stops sorted by position as (pos 0..1, rgb 0..1, opacity)).

    Stop line: ``c m y k r g b 2 opacity 6 midpoint position% Bs`` (each stop is listed twice in the file).
    """
    gradients = {}
    for name, body in re.findall(r"%AI5_BeginGradient: \((.*?)\)\r?\n(.*?)%AI5_EndGradient", text, re.S):
        header = re.search(r"\(.*?\) (\d) (\d+) Bd", body)
        stops = []
        for raw in body.replace("\r", "\n").split("\n"):
            line = (raw[2:] if raw.startswith("%_") else raw).strip()
            if line.endswith(" Bs"):
                numbers = line.split()[:-1]
                try:
                    values = [float(v) for v in numbers]
                except ValueError:
                    continue
                if len(values) >= 12:
                    stops.append((values[11] / 100.0, tuple(values[4:7]), values[8]))
        stops = sorted(set(stops))
        if header and stops:
            gradients[name] = (int(header.group(1)), stops)
    return gradients


def parse_native(text: str) -> Layer:
    """Build the layer / group / path tree. Returns a synthetic root layer."""
    gradients = parse_gradients(text)
    start = text.find("%AI5_BeginLayer")
    if start < 0:
        raise PuppetError("No layers found in the Illustrator data")
    root = Layer("<root>", True)
    layer = root
    containers: list[list] = [root.items]        # where finished objects go (layer items or open group items)
    group_stack: list[Group] = []
    header: list[str] = []
    fill: tuple | None = ("gray", 0.0)
    stroke: tuple | None = ("gray", 0.0)
    width = 1.0
    sub: list[list[tuple]] = []
    seg: list[tuple] | None = None
    compound: list | None = None
    cstate: tuple | None = None
    pending: Group | None = None
    opacity = 1.0
    gradient_fill: tuple | None = None
    in_gradient = False
    for raw in text[start:].replace("\r", "\n").split("\n"):
        line = raw[2:] if raw.startswith("%_") else raw
        line = line.strip()
        if not line:
            continue
        if line.startswith("%AI5_BeginLayer"):
            continue
        if line.startswith("%AI5_EndLayer"):
            if layer.parent is not None:
                layer = layer.parent
                containers = [layer.items]
                group_stack = []
            continue
        if line.endswith(" Lb"):
            header = line.split()
            continue
        if line.startswith("(") and line.endswith(" Ln"):
            child = Layer(line[1:line.rindex(") Ln")], bool(header) and header[0] == "1", parent=layer)
            layer.items.append(child)
            layer = child
            containers = [layer.items]
            group_stack = []
            continue
        if line.startswith("%"):
            continue
        if line.startswith("/XMLUID"):
            m = re.search(r"/XMLUID : \(([^)]*)\)", line)
            if m and pending is not None and pending.name is None:
                pending.name = decode_name(m.group(1))
            continue
        if line.startswith(("/", ";", "(")) or "/Real" in line or "/Bool" in line or "/Int" in line:
            continue
        pending = None   # any drawing/state operator ends the window in which a name can follow `U`
        stack: list[str] = []
        for token in _TOKEN.findall(line):
            if _NUMBER.match(token) or token.startswith(("(", "[")):
                stack.append(token)
                continue
            try:
                if token == "m":
                    if seg:
                        sub.append(seg)
                    seg = [("m", float(stack[-2]), float(stack[-1]))]
                elif token in ("l", "L"):
                    seg.append(("l", float(stack[-2]), float(stack[-1])))
                elif token in ("c", "C"):
                    seg.append(("c", *map(float, stack[-6:])))
                elif token in ("v", "V"):
                    seg.append(("v", *map(float, stack[-4:])))
                elif token in ("y", "Y"):
                    seg.append(("y", *map(float, stack[-4:])))
                elif token in ("k", "K"):
                    color = ("cmyk", *map(float, stack[-4:]))
                    fill, stroke = (color, stroke) if token == "k" else (fill, color)
                elif token in ("Xa", "XA"):      # CMYK + RGB (Illustrator RGB documents)
                    values = [float(v) for v in stack[-7:]]
                    color = ("rgb", *values[4:7])
                    fill, stroke = (color, stroke) if token == "Xa" else (fill, color)
                elif token == "Xy":
                    opacity = float(stack[-4]) if len(stack) >= 4 else 1.0
                elif token == "Bb":
                    in_gradient, gradient_fill = True, None
                elif token == "Bg":
                    names = [t for t in stack if t.startswith("(")]
                    numbers = [float(t) for t in stack if not t.startswith(("(", "["))]
                    definition = gradients.get(names[0][1:-1]) if names else None
                    if definition and len(numbers) >= 4:
                        gradient_fill = ("grad", definition[0], numbers[3], tuple(definition[1]))
                elif token == "BB":
                    in_gradient, gradient_fill = False, None
                elif token in ("g", "G"):
                    color = ("gray", float(stack[-1]))
                    fill, stroke = (color, stroke) if token == "g" else (fill, color)
                elif token in ("x", "X"):
                    numbers = [t for t in stack if not t.startswith(("(", "["))]
                    color = ("cmyk", *map(float, numbers[-5:-1]))
                    fill, stroke = (color, stroke) if token == "x" else (fill, color)
                elif token == "w":
                    width = float(stack[-1])
                elif token == "u":
                    group = Group()
                    containers[-1].append(group)
                    containers.append(group.items)
                    group_stack.append(group)
                elif token == "U":
                    if group_stack:
                        pending = group_stack.pop()
                        containers.pop()
                elif token == "*u":
                    compound, cstate = [], None
                elif token == "*U":
                    if compound:
                        containers[-1].append(Obj(compound, cstate[0], cstate[1], cstate[2], True, cstate[3]))
                    compound = None
                elif token in _PAINT:
                    if seg:
                        sub.append(seg)
                        seg = None
                    do_fill, do_stroke = _PAINT[token]
                    if sub and (do_fill or do_stroke):
                        f = (gradient_fill if (in_gradient and gradient_fill and do_fill) else (fill if do_fill else None))
                        st = stroke if do_stroke else None
                        if compound is not None:
                            compound.extend(sub)
                            cstate = cstate or (f, st, width, opacity)
                        else:
                            containers[-1].append(Obj(list(sub), f, st, width, False, opacity))
                    sub = []
            except (IndexError, ValueError):
                pass
            stack = []
    return root


# ---------------------------------------------------------------- tree helpers
def find_layer(root: Layer, path: list[str]) -> Layer:
    """Find a layer by name path, e.g. ['Puppet', '+Front', 'head']."""
    node = root
    for name in path:
        nxt = next((c for c in node.items if isinstance(c, Layer) and c.name == name), None)
        if nxt is None:
            raise PuppetError(f"Layer {'/'.join(path)!r} not found (missing {name!r}); available: "
                              f"{[c.name for c in node.items if isinstance(c, Layer)]}")
        node = nxt
    return node


def iter_objects(node, *, include_hidden: bool = False, skip_names: set[str] | None = None,
                 only_names: set[str] | None = None) -> Iterator[Obj]:
    """Objects of a layer/group subtree in paint order.

    Hidden child layers are skipped unless ``include_hidden``. Groups/layers named in ``skip_names``
    are left out; if ``only_names`` is given, only groups with those names (and, for a Layer node
    that is itself selected, nothing else) are drawn.
    """
    for item in node.items:
        if isinstance(item, Obj):
            if only_names is None:
                yield item
        elif isinstance(item, Group):
            if skip_names and item.name in skip_names:
                continue
            if only_names is not None and item.name in only_names:
                yield from iter_objects(item, include_hidden=include_hidden, skip_names=skip_names)
            else:
                yield from iter_objects(item, include_hidden=include_hidden, skip_names=skip_names,
                                        only_names=only_names)
        elif isinstance(item, Layer):
            if (not item.visible and not include_hidden) or (skip_names and item.name in skip_names):
                continue
            yield from iter_objects(item, include_hidden=include_hidden, skip_names=skip_names, only_names=only_names)


def list_groups(node, prefix: str = "") -> list[tuple[str, int]]:
    """(path, object count) of named groups below a node; for inspection."""
    out = []
    for item in node.items:
        if isinstance(item, Group):
            label = f"{prefix}[{item.name}]"
            out.append((label, sum(1 for _ in iter_objects(item, include_hidden=True))))
            out += list_groups(item, label + "/")
        elif isinstance(item, Layer):
            out += list_groups(item, f"{prefix}{item.name}/")
    return out


# ---------------------------------------------------------------- rendering
def cmyk_to_rgb(c: float, m: float, y: float, k: float) -> tuple[int, int, int]:
    """Polynomial approximation of Adobe's CMYK->sRGB conversion (as used by pdf.js)."""
    r = (255 + c * (-4.387332384609988 * c + 54.48615194189176 * m + 18.82290502165302 * y + 212.25662451639585 * k - 285.2331026137004)
         + m * (1.7149763477362134 * m - 5.6096736904047315 * y - 17.873870861415444 * k - 5.497006427196366)
         + y * (-2.5217340131683033 * y - 21.248923337353073 * k + 17.5119270841813)
         + k * (-21.86122147463605 * k - 189.48180835922747))
    g = (255 + c * (8.841041422036149 * c + 60.118027045597366 * m + 6.871425592049007 * y + 31.159100130055922 * k - 79.2970844816548)
         + m * (-15.310361306967817 * m + 17.575251261109482 * y + 131.35250912493976 * k - 190.9453302588951)
         + y * (4.444339102852739 * y + 9.8632861493405 * k - 24.86741582555878)
         + k * (-20.737325471181034 * k - 187.80453709719578))
    b = (255 + c * (0.8842522430003296 * c + 8.078677503112928 * m + 30.89978309703729 * y - 0.23883238689178934 * k - 14.183576799673286)
         + m * (10.49593273432072 * m + 63.02378494754052 * y + 50.606957656360734 * k - 112.23884253719248)
         + y * (0.03296041114873217 * y + 115.60384449646641 * k - 193.58209356861505)
         + k * (-22.33816807309886 * k - 180.12613974708367))
    return tuple(int(max(0, min(255, round(v)))) for v in (r, g, b))  # type: ignore[return-value]


def _rgb(color: tuple | None) -> tuple[int, int, int] | None:
    if color is None:
        return None
    if color[0] == "rgb":
        return tuple(int(round(255 * max(0.0, min(1.0, v)))) for v in color[1:4])  # type: ignore[return-value]
    if color[0] == "grad":                      # flat stand-in (mean stop colour) where a gradient is not drawable
        stops = color[3]
        return tuple(int(round(255 * sum(st[1][i] for st in stops) / len(stops))) for i in range(3))  # type: ignore[return-value]
    if color[0] == "cmyk":
        return cmyk_to_rgb(*color[1:5])
    value = int(round(255 * color[1]))
    return (value, value, value)


def _flatten(seg: list[tuple], steps: int = 10) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    cx = cy = 0.0
    for op in seg:
        if op[0] in ("m", "l"):
            cx, cy = op[1], op[2]
            points.append((cx, cy))
        else:
            if op[0] == "c":
                x1, y1, x2, y2, x3, y3 = op[1:]
            elif op[0] == "v":
                x1, y1 = cx, cy
                x2, y2, x3, y3 = op[1:]
            else:
                x1, y1, x3, y3 = op[1:]
                x2, y2 = x3, y3
            for i in range(1, steps + 1):
                t = i / steps
                u = 1 - t
                points.append((u ** 3 * cx + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t ** 3 * x3,
                               u ** 3 * cy + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t ** 3 * y3))
            cx, cy = x3, y3
    return points


def bounds(objects: list[Obj]) -> tuple[float, float, float, float] | None:
    """(xmin, ymin, xmax, ymax) of all path points in Illustrator units."""
    xs: list[float] = []
    ys: list[float] = []
    for obj in objects:
        for seg in obj.subpaths:
            for op in seg:
                xs += op[1::2]
                ys += op[2::2]
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


def _gradient_tile(fill: tuple, box: tuple[int, int], polys_bounds: tuple[float, float, float, float]) -> Image.Image:
    """RGBA gradient over an object's bounding box (an approximation of Illustrator's geometry).

    Linear gradients run along the stored angle across the box; radial ones from the box centre outward.
    Each stop carries its own opacity.
    """
    _, kind, angle, stops = fill
    width, height = box
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    if kind == 1:
        cx, cy = width / 2.0, height / 2.0
        radius = max(width, height) / 2.0 or 1.0
        t = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) / radius
    else:
        theta = math.radians(angle)
        dx, dy = math.cos(theta), -math.sin(theta)
        proj = xs * dx + ys * dy
        lo = min(0.0, width * dx, height * dy, width * dx + height * dy)
        hi = max(0.0, width * dx, height * dy, width * dx + height * dy)
        t = (proj - lo) / ((hi - lo) or 1.0)
    t = np.clip(t, 0.0, 1.0)
    positions = [st[0] for st in stops]
    channels = [np.interp(t, positions, [st[1][c] for st in stops]) for c in range(3)]
    alpha = np.interp(t, positions, [st[2] for st in stops])
    out = np.empty((height, width, 4), dtype=np.uint8)
    for c in range(3):
        out[..., c] = np.clip(channels[c] * 255.0, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def render_objects(objects: list[Obj], frame: tuple[float, float, int, int], scale: float,
                   supersample: int = 2) -> Image.Image:
    """Rasterise objects into an RGBA image. ``frame`` = (xmin, ymax, width_px, height_px) in AI units."""
    xmin, ymax, width, height = frame
    s = scale * supersample
    size = (width * supersample, height * supersample)
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    for obj in objects:
        fill, stroke = _rgb(obj.fill), _rgb(obj.stroke)
        polys = []
        for seg in obj.subpaths:
            pts = [((x - xmin) * s, (ymax - y) * s) for x, y in _flatten(seg)]
            if len(pts) >= 2:
                polys.append(pts)
        if not polys:
            continue
        flat = [p for poly in polys for p in poly]
        pad = (obj.width * s if stroke else 0) + 2
        x0, y0 = max(0, int(min(p[0] for p in flat) - pad)), max(0, int(min(p[1] for p in flat) - pad))
        x1, y1 = min(size[0], int(max(p[0] for p in flat) + pad) + 1), min(size[1], int(max(p[1] for p in flat) + pad) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        box = (x1 - x0, y1 - y0)
        if fill:
            mask = Image.new("1", box, 0)
            for poly in polys:
                part = Image.new("1", box, 0)
                ImageDraw.Draw(part).polygon([(x - x0, y - y0) for x, y in poly], fill=1)
                mask = ImageChops.logical_xor(mask, part)
            if obj.fill and obj.fill[0] == "grad":
                tile = _gradient_tile(obj.fill, box, (x0, y0, x1, y1))
                alpha = ImageChops.multiply(tile.getchannel("A"), mask.convert("L"))
            else:
                tile = Image.new("RGBA", box, fill + (255,))
                alpha = mask.convert("L")
            if obj.opacity < 0.999:
                alpha = alpha.point(lambda v, o=obj.opacity: int(v * o))
            tile.putalpha(alpha)
            canvas.alpha_composite(tile, (x0, y0))
        if stroke and obj.width > 0:
            mask = Image.new("L", box, 0)
            draw = ImageDraw.Draw(mask)
            for poly in polys:
                pts = [(x - x0, y - y0) for x, y in poly]
                if len(pts) > 2:
                    pts.append(pts[0])
                draw.line(pts, fill=255, width=max(1, round(obj.width * s)), joint="curve")
            tile = Image.new("RGBA", box, stroke + (255,))
            tile.putalpha(mask.point(lambda v, o=obj.opacity: int(v * o)) if obj.opacity < 0.999 else mask)
            canvas.alpha_composite(tile, (x0, y0))
    return canvas.convert("RGBa").resize((width, height), Image.Resampling.LANCZOS).convert("RGBA")


# ---------------------------------------------------------------- selectors and export
def _norm(name: str | None) -> str:
    return re.sub(r"[\s_+\-]", "", (name or "").lower())


def _luma(obj: Obj) -> float:
    rgb = _rgb(obj.fill) or _rgb(obj.stroke) or (0, 0, 0)
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def resolve(node: Layer, selector: str, **tokens: str) -> list[Obj]:
    """Objects selected by a ``/``-separated path of layer/group names (case, spaces and ``+`` ignored).

    ``.`` as the last part means only the node's own objects (and unnamed groups), not named children;
    a ``?dark`` / ``?light`` suffix on the last name keeps only dark or light fills.
    Hidden layers are included: the whole point is to reach alternate poses and expressions.
    """
    parts = selector.format(**tokens).split("/")
    current = node
    flt = None
    for part in parts:
        if part == ".":
            own: list[Obj] = []
            for item in current.items:
                if isinstance(item, Obj):
                    own.append(item)
                elif isinstance(item, Group) and item.name is None:
                    own.extend(iter_objects(item, include_hidden=True))
            return own
        name, _, flt_text = part.partition("?")
        flt = flt_text or None
        match = next((c for c in current.items if isinstance(c, (Layer, Group)) and _norm(c.name) == _norm(name)), None)
        if match is None:
            options = [c.name for c in current.items if isinstance(c, (Layer, Group)) and c.name]
            raise PuppetError(f"{selector!r}: no layer/group named {name!r}; available here: {options}")
        current = match
    objects = list(iter_objects(current, include_hidden=True))
    if flt == "dark":
        objects = [o for o in objects if _luma(o) < 90]
    elif flt == "light":
        objects = [o for o in objects if _luma(o) >= 90]
    return objects


EXPRESSIONS_MAP = {"neutral": "Normal", "happy": "Happy", "angry": "Angry", "sad": "Sad",
                   "surprised": "Surprised", "thinking": "worried"}
MOUTH_MAP = {"A": "M", "B": "Ee", "C": "Uh", "D": "Ah", "E": "Oh", "F": "W-Oo", "G": "F", "H": "L", "X": "Neutral"}
HAND_MAP = {"relaxed": "idle_gesture", "open": "open_hand_1_gesture",
            "point": "pointing 1 gesture", "fist": "fist_1_gesture"}


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")


def find_node(node, path: str):
    """Layer/Group addressed by a ``/`` path of names (case, spaces, ``+`` and ``_`` ignored); first match wins."""
    current = node
    for part in path.split("/"):
        match = next((c for c in current.items if isinstance(c, (Layer, Group)) and _norm(c.name) == _norm(part)), None)
        if match is None:
            options = [c.name for c in current.items if isinstance(c, (Layer, Group)) and c.name]
            raise PuppetError(f"{path!r}: no layer/group named {part!r}; available here: {options}")
        current = match
    return current


def _nelson_profile() -> dict:
    base = "head/{head}"
    mapping: dict[str, list[str]] = {
        "body": ["body/.", "body/Chest", "body/Legs"],
        "head": [f"{base}/Left Ear", f"{base}/Right Ear", f"{base}/Face?light", f"{base}/+Nose"],
        "hair_back": [f"{base}/Face?dark"],
        "hair_front": [f"{base}/."],
        "eyes_open": [f"{base}/+Left Eye/Left Eyeball", f"{base}/+Right Eye/Right Eyeball"],
        "pupils": [f"{base}/+Left Eye/+Left_Pupil", f"{base}/+Right Eye/+Right_Pupil"],
        "eyes_closed": [f"{base}/+Left Eye/left_blink", f"{base}/+Right Eye/right_blink"],
    }
    for ours, theirs in EXPRESSIONS_MAP.items():
        mapping[f"eyebrows_{ours}"] = [f"{base}/+ Left Eyebrow/{theirs}", f"{base}/+ Right Eyebrow/{theirs}"]
    for shape, viseme in MOUTH_MAP.items():
        mapping[f"mouth_{shape}"] = [f"{base}/Mouths/+Mouth/{viseme}"]
    return {"view": "Puppet/+Front", "head": "+Frontal", "mapping": mapping, "glasses": f"{base}/Glasses",
            "arms": {"names": ("+Right Arm", "+Left Arm"), "upper": "body/{arm}/.", "lower": None,
                     "hands": "body/{arm}/Hands", "canonical": {v: k for k, v in HAND_MAP.items()}},
            "head_pivot": 0.12, "views": None}


def _graphicmama_profile() -> dict:
    base = "Head/{head}"
    brows = {"neutral": "normal", "happy": "happy", "angry": "angry", "sad": "sad", "thinking": "down"}
    mapping: dict[str, list[str]] = {
        "body": ["Body/torso"],
        "head": [f"{base}/Face/face", f"{base}/Face/."],
        "hair_front": [f"{base}/Face/hair", f"{base}/+Hair_1"],
        "eyes_open": [f"{base}/Right_Eye/.", f"{base}/Right_Eye/shadow", f"{base}/Left_Eye/.", f"{base}/Left_Eye/shadow"],
        "pupils": [f"{base}/Right_Eye/+Right_Pupil", f"{base}/Left_Eye/+Left_Pupil"],
        "eyes_closed": [f"{base}/Right_Eye/Right_Blink", f"{base}/Left_Eye/Left_Blink"],
        "mouth_rest_happy": [f"{base}/Mouth/Smile"],
        "mouth_rest_surprised": [f"{base}/Mouth/Surprised"],
    }
    for ours, theirs in brows.items():
        mapping[f"eyebrows_{ours}"] = [f"{base}/+Right_Eyebrow/{theirs}", f"{base}/+Left_Eyebrow/{theirs}"]
    for shape, viseme in {"A": "M", "B": "Ee", "C": "D", "D": "Ah", "E": "Oh", "F": "W-Oo", "G": "F", "H": "L",
                          "X": "Neutral"}.items():
        mapping[f"mouth_{shape}"] = [f"{base}/Mouth/{viseme}"]
    for extra in ("R", "S", "Uh"):
        mapping[f"mouth_extra_{extra.lower()}"] = [f"{base}/Mouth/{extra}"]
    for number in (2, 3):
        mapping[f"hair_alt_{number}"] = [f"{base}/+Hair_{number}"]
    return {"view": "+Boy/+Frontal", "head": "+Frontal", "mapping": mapping, "glasses": None,
            "arms": {"names": ("+Right_Arm", "+left_Arm"), "upper": "Body/{arm}/upperarm", "lower": "Body/{arm}/forearm",
                     "hands": "Body/{arm}/r_hand",
                     "canonical": {"normal": "relaxed", "show_1": "open", "Point": "point"}},
            "head_pivot": 0.0,
            "views": {"+left_Quarter": 0.5, "+Right_Quarter": 0.5, "+Left_Profile": 1.0, "+Right_Profile": 1.0}}


PROFILES = {"nelson": _nelson_profile, "graphicmama": _graphicmama_profile}


def detect_profile(root: Layer) -> str:
    names = {_norm(c.name) for c in root.items if isinstance(c, Layer)}
    if "puppet" in names:
        return "nelson"
    return "graphicmama"


def default_mapping() -> dict[str, list[str]]:
    """Layer -> selectors for the stock "Nelson"-style puppet (kept for compatibility)."""
    return _nelson_profile()["mapping"]


def _bottom_pivot(image: Image.Image) -> tuple[float, float] | None:
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.nonzero(alpha > 16)
    if ys.size == 0:
        return None
    bottom, top = int(ys.max()), int(ys.min())
    band = ys > bottom - max(2, int(0.05 * (bottom - top + 1)))
    return float(xs[band].mean()), float(bottom - 0.02 * (bottom - top + 1))


def _select(view_root, mapping: dict[str, list[str]], tokens: dict[str, str]) -> tuple[dict[str, list[Obj]], list[str]]:
    selected: dict[str, list[Obj]] = {}
    warnings: list[str] = []
    for layer_name, selectors in mapping.items():
        collected: list[Obj] = []
        for selector in selectors:
            try:
                collected += resolve(view_root, selector, **tokens)
            except PuppetError as exc:
                warnings.append(f"{layer_name}: {exc}")
        if collected:
            selected[layer_name] = collected
        else:
            warnings.append(f"{layer_name}: nothing found; layer skipped")
    return selected, warnings


def export_character(root: Layer, out_dir: Path, *, canvas: tuple[int, int] = (1024, 768),
                     profile: str | None = None, view: str | None = None, head_view: str | None = None,
                     glasses: bool = False, mapping: dict[str, list[str]] | None = None,
                     all_layers: bool = False, export_views: bool = True) -> dict:
    """Render a puppet's parts into a ready ``assets/characters/char_N`` folder (layers + rig.json).

    Besides the rig layers it exports every hand/prop pose, optional head views (``views/<name>/``, used
    for head turns) and, with ``all_layers``, every named group of the body and head as ``all_layers/*.png``.
    """
    import json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = PROFILES[profile or detect_profile(root)]()
    view_root = find_node(root, view or spec["view"])
    head_name = head_view or spec["head"]
    mapping = dict(mapping or spec["mapping"])
    if glasses and spec.get("glasses"):
        mapping["accessory_front"] = [spec["glasses"]]
    tokens = {"head": head_name}
    selected, warnings = _select(view_root, mapping, tokens)

    # ---- arms (image-left arm is "L", whichever name the puppet uses) and every hand/prop pose
    arm_spec = spec["arms"]
    arms = []
    for arm_name in arm_spec["names"]:
        try:
            upper = resolve(view_root, arm_spec["upper"].format(arm=arm_name))
        except PuppetError as exc:
            warnings.append(str(exc))
            continue
        box = bounds(upper)
        if box:
            arms.append(((box[0] + box[2]) / 2, arm_name, upper))
    sides: dict[str, str] = {}
    for rank, (_, arm_name, upper) in enumerate(sorted(arms)):
        side = "L" if rank == 0 else "R"
        sides[side] = arm_name
        selected[f"arm_{side}_upper"] = upper
        if arm_spec["lower"]:
            try:
                selected[f"arm_{side}_lower"] = resolve(view_root, arm_spec["lower"].format(arm=arm_name))
            except PuppetError as exc:
                warnings.append(str(exc))
        try:
            hands_root = find_node(view_root, arm_spec["hands"].format(arm=arm_name))
        except PuppetError as exc:
            warnings.append(str(exc))
            continue
        for group in [c for c in hands_root.items if isinstance(c, (Group, Layer)) and c.name]:
            objects = list(iter_objects(group, include_hidden=True))
            if objects:
                canonical = arm_spec["canonical"].get(group.name) or slug(group.name)
                selected.setdefault(f"hand_{side}_{canonical}", objects)
        if arm_spec["lower"] is None:   # Nelson-style: the listed hand poses are authored per group name
            for ours, theirs in HAND_MAP.items():
                try:
                    selected[f"hand_{side}_{ours}"] = resolve(view_root, f"{arm_spec['hands'].format(arm=arm_name)}/{theirs}")
                except PuppetError as exc:
                    warnings.append(f"hand_{side}_{ours}: {exc}")

    core = [o for key in ("body", "head", "hair_back", "hair_front") for o in selected.get(key, [])]
    box = bounds(core or [o for objs in selected.values() for o in objs])
    if box is None:
        raise PuppetError("Nothing could be selected; run with --list to inspect the layer names")
    xmin, ymin, xmax, ymax = box
    width_px, height_px = canvas
    # The figure fills 80% of the artboard height: ~17% headroom lets a raised arm stay inside the artboard.
    scale = 0.80 * height_px / (ymax - ymin)
    frame = ((xmin + xmax) / 2 - width_px / scale / 2, ymax + 0.17 * height_px / scale, width_px, height_px)

    def to_px(x: float, y: float) -> tuple[float, float]:
        return ((x - frame[0]) * scale, (frame[1] - y) * scale)

    rendered: dict[str, Image.Image] = {}
    for name, objects in selected.items():
        rendered[name] = render_objects(objects, frame, scale)
        rendered[name].save(out_dir / f"{name}.png")

    pivots: dict[str, list[float]] = {}
    skin = bounds(selected.get("head", [])) or box
    face_h = skin[3] - skin[1]
    pivots["head"] = [round(v, 1) for v in to_px((skin[0] + skin[2]) / 2, skin[1] + spec["head_pivot"] * face_h)]
    pivots["hair"] = [round(v, 1) for v in to_px((skin[0] + skin[2]) / 2, skin[3] - 0.1 * face_h)]
    if arm_spec["lower"] is None:       # one-piece arm: wrist = bottom of the sleeve
        for side in sides:
            upper_img = rendered.get(f"arm_{side}_upper")
            if upper_img is None:
                continue
            ys, xs = np.nonzero(np.asarray(upper_img.getchannel("A")) > 16)
            top_band = ys < ys.min() + max(2, int(0.06 * (ys.max() - ys.min() + 1)))
            pivots[f"arm_{side}_upper"] = [round(float(xs[top_band].mean()), 1), round(float(ys.min()) + 12.0, 1)]
            wrist = _bottom_pivot(upper_img)
            if wrist:
                for name in [n for n in rendered if n.startswith(f"hand_{side}_")]:
                    pivots[name] = [round(wrist[0], 1), round(wrist[1], 1)]

    # ---- head views for head turns
    view_facing: dict[str, float] = {}
    if export_views and spec.get("views"):
        head_group = find_node(view_root, "Head")
        for view_name, magnitude in spec["views"].items():
            try:
                find_node(head_group, view_name)
            except PuppetError:
                continue
            view_tokens = {"head": view_name}
            parts, view_warnings = _select(view_root, {k: v for k, v in mapping.items()
                                                       if not k.startswith(("body", "arm_", "hand_"))}, view_tokens)
            warnings += [f"[{view_name}] {w}" for w in view_warnings if "nothing found" not in w]
            folder = out_dir / "views" / slug(view_name)
            folder.mkdir(parents=True, exist_ok=True)
            images = {}
            for name, objects in parts.items():
                images[name] = render_objects(objects, frame, scale)
                images[name].save(folder / f"{name}.png")
            pupil, head_img = images.get("pupils"), images.get("head")
            pbox = pupil.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox() if pupil else None
            hbox = head_img.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox() if head_img else None
            if pbox and hbox:
                offset = ((pbox[0] + pbox[2]) / 2 - (hbox[0] + hbox[2]) / 2) / max(1.0, (hbox[2] - hbox[0]) / 2)
                view_facing[slug(view_name)] = round(math.copysign(magnitude, offset), 2)
            else:
                warnings.append(f"[{view_name}] could not measure which way the head faces; view not used")

    config = {"pivots": pivots, "canvas": list(canvas), "views": view_facing}
    (out_dir / "rig.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    all_files = 0
    if all_layers:
        all_files = export_all_layers(view_root, head_name, out_dir / "all_layers", frame, scale)
    return {"written": sorted(rendered), "warnings": warnings, "pivots": pivots, "canvas": canvas,
            "views": view_facing, "all_layers": all_files}


def export_all_layers(view_root, head_name: str, folder: Path, frame: tuple, scale: float,
                      max_depth: int = 5) -> int:
    """Every named layer/group of the body and the chosen head view as its own full-artboard PNG, plus index.json."""
    import json

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    index = []
    seen: set[str] = set()

    def visit(node, trail: list[str], depth: int) -> None:
        for child in node.items:
            if not isinstance(child, (Group, Layer)):
                continue
            label = child.name
            if label is not None and not (depth == 0 and child.name in {"Head"}):
                path = trail + [label]
                objects = list(iter_objects(child, include_hidden=True))
                if objects:
                    stem = "__".join(slug(p) or "x" for p in path)
                    while stem in seen:
                        stem += "_"
                    seen.add(stem)
                    render_objects(objects, frame, scale).save(folder / f"{stem}.png")
                    index.append({"path": "/".join(path), "file": f"{stem}.png", "objects": len(objects)})
                if depth + 1 < max_depth:
                    visit(child, path, depth + 1)
            elif depth + 1 < max_depth:
                visit(child, trail, depth + 1)

    visit(view_root, [], 0)
    try:
        head_group = find_node(find_node(view_root, "Head"), head_name)
        visit(head_group, ["Head", head_name.strip("+")], 1)
    except PuppetError:
        pass
    (folder / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return len(index)
