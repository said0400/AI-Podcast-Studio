from pathlib import Path

from PIL import Image

from ai_podcast_studio.animation import CharacterRig


def _rig_with(tmp_path: Path, **layers: tuple[int, int, int, int]) -> CharacterRig:
    folder = tmp_path / "char_1"
    folder.mkdir()
    for name, color in layers.items():
        image = Image.new("RGBA", (512, 768), (0, 0, 0, 0))
        image.paste(Image.new("RGBA", (40, 40), color), (400, 100))
        image.save(folder / f"{name}.png")
    return CharacterRig(folder)


def test_only_one_hand_pose_is_drawn_and_gestures_swap_it(tmp_path: Path):
    rig = _rig_with(tmp_path, hand_idle=(255, 0, 0, 255), hand_wave=(0, 255, 0, 255))
    idle = rig.render(1.0)
    assert idle.getpixel((420, 120))[:3] == (255, 0, 0)
    waving = rig.render(1.0, gesture="wave")
    assert waving.getpixel((420, 120))[:3] == (0, 255, 0)
    assert rig.render(1.0, gesture="point").getpixel((420, 120))[:3] == (255, 0, 0)  # no hand_point art: rest


def test_pupils_are_hidden_while_blinking(tmp_path: Path):
    rig = _rig_with(tmp_path, pupils=(0, 0, 255, 255))
    # find a blink time and an open-eye time for this character's phase
    blink_t = next(t / 100 for t in range(0, 470) if 0.12 < (t / 100 + rig._blink_offset) % 4.7 < 0.24)
    open_t = next(t / 100 for t in range(0, 470) if not 0.12 < (t / 100 + rig._blink_offset) % 4.7 < 0.24)
    assert rig.render(blink_t).getpixel((420, 120))[3] == 0
    assert rig.render(open_t).getpixel((420, 120))[3] > 0
