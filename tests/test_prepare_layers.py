import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ai_podcast_studio.animation import LAYER_NAMES, LEGACY_HAND_LAYERS

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_layers", ROOT / "scripts" / "prepare_layers.py")
prep = importlib.util.module_from_spec(spec)
sys.modules["prepare_layers"] = prep
spec.loader.exec_module(prep)

GREEN = (0, 255, 0)


def gen(path: Path, boxes, bg=GREEN, size=1024, shape="rect"):
    """Anti-aliased synthetic 'generator output': coloured shapes on a flat background."""
    scale = 2
    image = Image.new("RGB", (size * scale, size * scale), bg)
    draw = ImageDraw.Draw(image)
    for box, colour in boxes:
        scaled = [v * scale for v in box]
        (draw.ellipse if shape == "ellipse" else draw.rectangle)(scaled, fill=colour)
    image.resize((size, size), Image.Resampling.LANCZOS).save(path)


def test_key_to_alpha_removes_background_and_green_fringe(tmp_path: Path):
    gen(tmp_path / "a.png", [((300, 300, 700, 700), (200, 40, 40))], shape="ellipse")
    layer = prep.load_layer(tmp_path / "a.png", None, 40, 110)
    pixels = np.asarray(layer).astype(int)
    assert pixels[5, 5, 3] == 0 and pixels[500, 500, 3] == 255
    edge = pixels[pixels[..., 3] > 40]
    assert (edge[:, 1] <= np.maximum(edge[:, 0], edge[:, 2]) + 12).all()   # no green halo left


def test_auto_key_detects_magenta_and_transparent_input_is_kept(tmp_path: Path):
    gen(tmp_path / "m.png", [((300, 300, 600, 600), (20, 200, 40))], bg=(255, 0, 255))
    assert prep.load_layer(tmp_path / "m.png", None, 40, 110).getpixel((10, 10))[3] == 0
    already = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    already.putpixel((5, 5), (9, 9, 9, 255))
    already.save(tmp_path / "t.png")
    assert prep.load_layer(tmp_path / "t.png", None, 40, 110).getpixel((5, 5)) == (9, 9, 9, 255)


def _fill_core(src: Path, with_arms=True):
    gen(src / "body.png", [((380, 500, 640, 960), (50, 50, 200))])
    gen(src / "head.png", [((330, 80, 690, 480), (240, 200, 160))])
    gen(src / "eyes_open.png", [((420, 240, 480, 290), (255, 255, 255)), ((540, 240, 600, 290), (255, 255, 255))])
    for name in ("eyes_closed", "pupils"):
        gen(src / f"{name}.png", [((425, 255, 475, 270), (10, 10, 10)), ((545, 255, 595, 270), (10, 10, 10))])
    for expr in ("neutral", "happy", "angry", "sad"):
        gen(src / f"eyebrows_{expr}.png", [((420, 200, 480, 210), (60, 40, 30)), ((540, 200, 600, 210), (60, 40, 30))])
    for shape in "ABCDEFGHX":
        gen(src / f"mouth_{shape}.png", [((480, 360, 540, 380), (110, 30, 40))])
    if with_arms:
        gen(src / "arms_upper.png", [((290, 500, 340, 650), (50, 50, 200)), ((680, 500, 730, 650), (50, 50, 200))])
        gen(src / "arms_lower.png", [((290, 640, 340, 780), (50, 50, 200)), ((680, 640, 730, 780), (50, 50, 200))])
        gen(src / "hands_relaxed.png", [((285, 770, 345, 840), (240, 200, 160)), ((675, 770, 735, 840), (240, 200, 160))])


def test_full_prepare_splits_sheets_validates_and_renders_previews(tmp_path: Path):
    src, dst = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _fill_core(src)
    code = prep.main([str(src), str(dst), "--canvas", "512x512"])
    assert code == 0
    for name in ("arm_L_upper", "arm_R_upper", "arm_L_lower", "arm_R_lower", "hand_L_relaxed", "hand_R_relaxed"):
        assert (dst / f"{name}.png").is_file()
    assert Image.open(dst / "body.png").size == (512, 512)
    left = np.asarray(Image.open(dst / "arm_L_upper.png").getchannel("A"))
    right = np.asarray(Image.open(dst / "arm_R_upper.png").getchannel("A"))
    assert left[:, 256:].max() == 0 and left[:, :256].max() > 0
    assert right[:, :256].max() == 0 and right[:, 256:].max() > 0
    assert (dst / "_preview_idle.png").is_file() and (dst / "_preview_wave.png").is_file()


def test_missing_required_layers_are_reported_and_mirror_fills_other_side(tmp_path: Path, capsys):
    src, dst = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    gen(src / "body.png", [((380, 500, 640, 960), (50, 50, 200))])
    gen(src / "arm_R_upper.png", [((680, 500, 730, 650), (50, 50, 200))])
    code = prep.main([str(src), str(dst), "--canvas", "256x256"])
    out = capsys.readouterr().out
    assert code == 1 and "MISSING required layers" in out and "mouth_X" in out
    assert (dst / "arm_L_upper.png").is_file()
    assert "arm_L_upper: mirrored" in out
    mirrored = np.asarray(Image.open(dst / "arm_L_upper.png").getchannel("A"))
    assert mirrored[:, :128].max() > 0 and mirrored[:, 128:].max() == 0


def test_face_parts_are_centred_on_shared_anchors(tmp_path: Path):
    src, dst = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    for i, shape in enumerate("ABCX"):  # generator drift: each mouth lands in a slightly different place
        gen(src / f"mouth_{shape}.png", [((480 + 7 * i, 360 - 5 * i, 540 + 7 * i, 380 - 5 * i), (110, 30, 40))])
    prep.prepare(src, dst, canvas=(1024, 1024))
    centres = []
    for shape in "ABCX":
        box = prep.bbox_of(Image.open(dst / f"mouth_{shape}.png"))
        centres.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
    assert max(c[0] for c in centres) - min(c[0] for c in centres) <= 1.5
    assert max(c[1] for c in centres) - min(c[1] for c in centres) <= 1.5


def test_edge_touching_and_short_artboard_arms_are_warned(tmp_path: Path):
    src, dst = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    gen(src / "hair_back.png", [((0, 100, 300, 400), (90, 60, 40))])      # touches the left edge
    gen(src / "arms_upper.png", [((60, 300, 110, 500), (50, 50, 200)), ((914, 300, 964, 500), (50, 50, 200))])
    gen(src / "arms_lower.png", [((60, 490, 110, 800), (50, 50, 200)), ((914, 490, 964, 800), (50, 50, 200))])
    report = prep.prepare(src, dst, canvas=(1024, 1024))
    assert any("hair_back" in w and "edge" in w for w in report["warnings"])
    assert any("arm_L" in w and "clipped" in w for w in report["warnings"])
