import json
from pathlib import Path

import numpy as np
from PIL import Image

from ai_podcast_studio.animation import (CharacterRig, _Part, auto_pivot, rotation_matrix,
                                         translation_matrix)

SIZE = (640, 640)


def _save(folder: Path, name: str, box: tuple[int, int, int, int], color=(200, 50, 50, 255), size=SIZE):
    folder.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    image.paste(Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), color), box[:2])
    image.save(folder / f"{name}.png")


def _bbox(image: Image.Image):
    return image.getchannel("A").point(lambda v: 255 if v > 40 else 0).getbbox()


def _arms_rig(tmp_path: Path) -> CharacterRig:
    folder = tmp_path / "char_1"
    _save(folder, "body", (270, 300, 370, 600), (50, 50, 200, 255))
    for side, x in (("R", 390), ("L", 220)):  # image-right and image-left arms, hanging down
        _save(folder, f"arm_{side}_upper", (x, 300, x + 30, 400))
        _save(folder, f"arm_{side}_lower", (x, 390, x + 30, 490))
        _save(folder, f"hand_{side}_relaxed", (x - 3, 485, x + 33, 530), (250, 200, 150, 255))
    return CharacterRig(folder)


def test_part_identity_transform_reproduces_layer():
    image = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    image.paste(Image.new("RGBA", (50, 80), (10, 200, 30, 255)), (100, 120))
    out, (left, top) = _Part(image).render(np.eye(3), SIZE)
    canvas = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    canvas.alpha_composite(out, (left, top))
    assert np.abs(np.asarray(canvas, dtype=int) - np.asarray(image, dtype=int)).max() <= 2


def test_auto_pivot_is_centre_of_top_edge_and_rotation_is_clockwise():
    image = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    image.paste(Image.new("RGBA", (40, 200), (1, 1, 1, 255)), (300, 100))
    px, py = auto_pivot(image)
    assert abs(px - 319.5) < 1 and abs(py - 120) < 1
    # a point straight below the pivot swings toward screen-left for a positive (clockwise) angle
    moved = rotation_matrix(90, (px, py)) @ np.array([px, py + 100, 1.0])
    assert moved[0] < px - 90 and abs(moved[1] - py) < 1


def test_wave_raises_arm_outward_on_both_sides_and_idle_is_unchanged(tmp_path: Path):
    rig = _arms_rig(tmp_path)
    assert rig._has_arms and not any("/arm_" in w or "/hand_" in w for w in rig.warnings)
    idle = _bbox(rig.render(1.0))
    wave_r = rig.render(1.0, gesture="wave", gesture_time=1.0, gesture_arm="right")
    wave_l = rig.render(1.0, gesture="wave", gesture_time=1.0, gesture_arm="left")
    assert _bbox(wave_r)[2] > idle[2] + 40   # right arm reaches farther right
    assert _bbox(wave_l)[0] < idle[0] - 40   # left arm reaches farther left
    assert _bbox(wave_r)[1] < idle[1]         # raised above the idle top
    # gesture ends: arm returns to rest
    assert abs(_bbox(rig.render(1.0, gesture="wave", gesture_time=2.499, gesture_duration=2.5))[2] - idle[2]) < 12


def test_hair_neck_accessory_and_pivot_override(tmp_path: Path):
    folder = tmp_path / "char_1"
    _save(folder, "head", (200, 100, 440, 340), (240, 200, 160, 255))
    _save(folder, "hair_back", (180, 80, 460, 360), (90, 60, 40, 255))
    _save(folder, "hair_front", (210, 90, 430, 160), (90, 60, 40, 255))
    _save(folder, "neck", (290, 330, 350, 400), (240, 200, 160, 255))
    _save(folder, "accessory_front", (230, 180, 410, 200), (0, 0, 0, 255))
    (folder / "rig.json").write_text(json.dumps({"pivots": {"head": [320, 330]}}))
    rig = CharacterRig(folder)
    assert rig._pivots["head"] == (320.0, 330.0)
    frame = rig.render(1.0, energy=0.5)
    assert frame.size == SIZE and _bbox(frame) is not None
    assert frame.getpixel((320, 190))[3] > 0  # glasses/accessory drawn over the head


def test_expression_crossfades_and_expression_eyes_replace_pupils(tmp_path: Path):
    folder = tmp_path / "char_1"
    _save(folder, "head", (0, 0, 4, 4))
    _save(folder, "eyebrows_neutral", (250, 250, 390, 330), (255, 0, 0, 255))
    _save(folder, "eyebrows_happy", (250, 250, 390, 330), (0, 255, 0, 255))
    _save(folder, "pupils", (260, 400, 380, 450), (0, 0, 255, 255))
    _save(folder, "eyes_happy", (260, 520, 380, 560), (255, 255, 0, 255))
    rig = CharacterRig(folder)
    rig.render(0.0)
    start = rig.render(0.001, expression="happy").getpixel((320, 290))
    middle = rig.render(0.10, expression="happy").getpixel((320, 290))
    end = rig.render(0.5, expression="happy").getpixel((320, 290))
    assert start[0] > 200 and end[1] > 200 and end[0] < 40          # red -> green
    assert 40 < middle[1] < 240 and middle[3] > 200                  # blended in between
    assert rig.render(0.5, expression="happy").getpixel((320, 425))[3] == 0   # pupils replaced by eyes_happy
    assert rig.render(0.6, expression="happy").getpixel((320, 540))[3] > 0


def test_half_blink_frames_use_eyes_half_when_present(tmp_path: Path):
    folder = tmp_path / "char_1"
    _save(folder, "head", (0, 0, 4, 4))
    _save(folder, "eyes_open", (250, 250, 390, 290), (255, 255, 255, 255))
    _save(folder, "eyes_half", (250, 270, 390, 290), (0, 255, 255, 255))
    _save(folder, "eyes_closed", (250, 280, 390, 286), (0, 0, 0, 255))
    rig = CharacterRig(folder)
    def at(cycle):  # time whose blink cycle equals ``cycle``
        return (cycle - rig._blink_offset) % 4.7
    assert rig.render(at(0.135)).getpixel((320, 280))[:3] == (0, 255, 255)  # half
    assert rig.render(at(0.18)).getpixel((320, 283))[:3] == (0, 0, 0)       # closed
    assert rig.render(at(1.0)).getpixel((320, 270))[:3] == (255, 255, 255)  # open


def test_canvas_autodetect_and_prescale(tmp_path: Path):
    folder = tmp_path / "char_1"
    _save(folder, "body", (200, 300, 440, 620))
    rig = CharacterRig(folder)
    assert rig.canvas_size == SIZE and rig.render(1.0).size == SIZE
    scaled = CharacterRig(folder, render_height=320)
    assert scaled.canvas_size == (320, 320) and scaled.render(1.0).size == (320, 320)


def test_one_piece_arm_still_carries_its_hand(tmp_path: Path):
    folder = tmp_path / "char_1"
    _save(folder, "body", (270, 300, 370, 600), (50, 50, 200, 255))
    _save(folder, "arm_R_upper", (390, 300, 420, 480))
    _save(folder, "hand_R_relaxed", (385, 480, 425, 530), (250, 200, 150, 255))
    rig = CharacterRig(folder)
    idle = rig.render(1.0)
    assert idle.getpixel((405, 505))[:3] == (250, 200, 150)            # hand drawn without a forearm layer
    waved = rig.render(1.0, gesture="wave", gesture_time=1.0)
    assert waved.getpixel((405, 505))[3] == 0 and _bbox(waved)[2] > _bbox(idle)[2] + 40


def test_extra_hand_poses_hold_gestures_and_rest_mouths(tmp_path: Path):
    folder = tmp_path / "char_1"
    _save(folder, "body", (270, 300, 370, 600), (50, 50, 200, 255))
    _save(folder, "head", (0, 0, 4, 4))
    _save(folder, "arm_R_upper", (390, 300, 420, 400))
    _save(folder, "arm_R_lower", (390, 390, 420, 480))
    _save(folder, "hand_R_relaxed", (385, 480, 425, 520), (250, 200, 150, 255))
    _save(folder, "hand_R_pen", (385, 480, 425, 520), (0, 150, 0, 255))     # a prop pose with a free-form name
    _save(folder, "mouth_X", (300, 330, 340, 345), (0, 0, 0, 255))
    _save(folder, "mouth_rest_happy", (300, 330, 340, 345), (255, 0, 255, 255))
    rig = CharacterRig(folder)
    assert "hand_R_pen" in rig.layers and "mouth_rest_happy" in rig.layers   # discovered without being listed anywhere
    assert rig.render(1.0).getpixel((405, 500))[:3] == (250, 200, 150)
    holding = rig.render(1.0, gesture="pen", gesture_time=1.0, gesture_arm="right")
    assert holding.getpixel((405, 500))[3] == 0 and _bbox(holding) != _bbox(rig.render(1.0))
    assert rig.render(1.0, expression="happy", mouth="X").getpixel((320, 337))[:3] == (255, 0, 255)
    rig.render(2.0, expression="happy")
    assert rig.render(3.0, expression="happy", mouth="X").getpixel((320, 337))[:3] == (255, 0, 255)
    assert rig.render(3.0, expression="happy", mouth="D").getpixel((320, 337))[:3] != (255, 0, 255)   # speaking uses the viseme


def test_head_turns_use_the_view_that_matches_the_gaze_with_hysteresis(tmp_path: Path):
    folder = tmp_path / "char_1"
    _save(folder, "head", (200, 100, 440, 340), (200, 100, 50, 255))
    _save(folder, "body", (270, 340, 370, 600), (50, 50, 200, 255))
    _save(folder / "views" / "right_quarter", "head", (200, 100, 440, 340), (30, 200, 30, 255))
    _save(folder / "views" / "left_quarter", "head", (200, 100, 440, 340), (30, 30, 200, 255))
    (folder / "rig.json").write_text(json.dumps({"views": {"right_quarter": 0.5, "left_quarter": -0.5}}))
    rig = CharacterRig(folder)
    assert set(rig._views) == {"frontal", "right_quarter", "left_quarter"}
    at = lambda **kw: rig.render(1.0, **kw).getpixel((320, 220))[:3]
    assert at() == (200, 100, 50)
    assert at(look=0.95, listening=True) == (30, 200, 30)
    assert at(look=0.45, listening=True) == (30, 200, 30)            # hysteresis: stays on the quarter view
    assert at(look=-0.95, listening=True) == (30, 30, 200)
    assert at(look=0.0) == (200, 100, 50)
