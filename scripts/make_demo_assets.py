"""Generate simple original placeholder art for local smoke tests."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SIZE = (512, 768)
COLORS = [(226, 125, 82, 255), (80, 151, 185, 255), (157, 114, 190, 255)]


def layer() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    return image, ImageDraw.Draw(image)


ARTBOARD = (1024, 768)  # wider than the drawing so raised arms are not clipped


def save(image: Image.Image, folder: Path, name: str) -> None:
    board = Image.new("RGBA", ARTBOARD, (0, 0, 0, 0))
    board.paste(image, ((ARTBOARD[0] - image.width) // 2, 0))
    board.save(folder / f"{name}.png")


def make_character(folder: Path, color: tuple[int, int, int, int]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    im, d = layer(); d.rounded_rectangle((135, 330, 377, 745), 75, fill=color, outline=(48, 44, 60, 255), width=8); save(im, folder, "body")
    im, d = layer(); d.ellipse((80, 70, 432, 440), fill=(248, 204, 156, 255), outline=(48, 44, 60, 255), width=8); save(im, folder, "head")
    im, d = layer(); d.ellipse((160, 210, 215, 270), fill=(255,255,255,255)); d.ellipse((295,210,350,270),fill=(255,255,255,255)); save(im, folder, "eyes_open")
    im, d = layer(); d.arc((158, 225, 218, 266), 0, 180, fill=(40,35,40,255), width=6); d.arc((292,225,352,266),0,180,fill=(40,35,40,255),width=6); save(im, folder, "eyes_closed")
    im, d = layer(); d.ellipse((180, 225, 205, 257), fill=(35,45,65,255)); d.ellipse((315,225,340,257),fill=(35,45,65,255)); save(im, folder, "pupils")
    for name, color_brow in [("eyebrows_neutral",(65,45,35,255)),("eyebrows_happy",(65,45,35,255)),("eyebrows_angry",(120,30,35,255)),("eyebrows_sad",(50,60,90,255))]:
        im,d=layer(); d.line((158,192,220,185),fill=color_brow,width=10); d.line((290,185,352,192),fill=color_brow,width=10); save(im,folder,name)
    for shape in "ABCDEFGH":
        im,d=layer(); width=26+4*(ord(shape)-ord('A')); d.ellipse((256-width//2, 335, 256+width//2, 335+18+2*(ord(shape)-ord('A'))), fill=(115,32,48,255)); save(im,folder,f"mouth_{shape}")
    im,d=layer(); d.arc((238,333,274,340),0,180,fill=(95,48,46,255),width=4); save(im,folder,"mouth_X")
    skin, edge = (248, 204, 156, 255), (48, 44, 60, 255)
    for name in ("hand_idle", "hand_point", "hand_think", "hand_wave"):
        im, d = layer()
        if name == "hand_idle": d.ellipse((365, 455, 415, 505), fill=skin, outline=edge, width=5)
        elif name == "hand_wave": d.ellipse((390, 300, 475, 385), fill=skin, outline=edge, width=6)
        elif name == "hand_point": d.line((360, 480, 470, 425), fill=skin, width=28)
        elif name == "hand_think": d.ellipse((330, 330, 380, 380), fill=skin, outline=edge, width=5)
        save(im, folder, name)


SKIN, EDGE, HAIR = (248, 204, 156, 255), (48, 44, 60, 255), (96, 62, 44, 255)


def make_extended_layers(folder: Path, color: tuple[int, int, int, int]) -> None:
    """Optional rig layers: neck, hair, accessory, extra expressions, jointed arms and hands."""
    im, d = layer(); d.rounded_rectangle((226, 400, 286, 470), 20, fill=SKIN, outline=EDGE, width=6); save(im, folder, "neck")
    im, d = layer(); d.ellipse((58, 36, 454, 470), fill=HAIR, outline=EDGE, width=6); save(im, folder, "hair_back")
    im, d = layer(); d.chord((80, 56, 432, 250), 180, 360, fill=HAIR, outline=EDGE, width=6); save(im, folder, "hair_front")
    im, d = layer(); d.ellipse((148, 196, 226, 282), outline=EDGE, width=6); d.ellipse((286, 196, 364, 282), outline=EDGE, width=6); d.line((226, 232, 286, 232), fill=EDGE, width=6); save(im, folder, "accessory_front")
    im, d = layer()
    for x in (160, 295): d.ellipse((x, 228, x + 55, 270), fill=(255, 255, 255, 255)); d.rectangle((x - 2, 218, x + 57, 246), fill=SKIN)
    save(im, folder, "eyes_half")
    im, d = layer(); d.arc((158, 215, 218, 262), 180, 360, fill=(40, 35, 40, 255), width=7); d.arc((292, 215, 352, 262), 180, 360, fill=(40, 35, 40, 255), width=7); save(im, folder, "eyes_happy")
    im, d = layer()
    for x in (152, 288): d.ellipse((x, 195, x + 72, 278), fill=(255, 255, 255, 255), outline=EDGE, width=4); d.ellipse((x + 24, 222, x + 48, 252), fill=(35, 45, 65, 255))
    save(im, folder, "eyes_surprised")
    im, d = layer()
    for x in (160, 295): d.ellipse((x, 222, x + 55, 270), fill=(255, 255, 255, 255)); d.ellipse((x + 15, 232, x + 40, 262), fill=(35, 45, 65, 255))
    d.polygon([(150, 205), (226, 232), (226, 215)], fill=SKIN); d.polygon([(362, 205), (286, 232), (286, 215)], fill=SKIN)
    save(im, folder, "eyes_angry")
    im, d = layer()
    for x in (160, 295): d.ellipse((x, 230, x + 55, 275), fill=(255, 255, 255, 255)); d.ellipse((x + 15, 245, x + 40, 272), fill=(35, 45, 65, 255))
    save(im, folder, "eyes_sad")
    im, d = layer()
    for x in (160, 295): d.ellipse((x, 222, x + 55, 270), fill=(255, 255, 255, 255)); d.ellipse((x + 28, 226, x + 50, 250), fill=(35, 45, 65, 255))
    save(im, folder, "eyes_thinking")
    im, d = layer(); d.line((158, 162, 220, 150), fill=(65, 45, 35, 255), width=10); d.line((290, 150, 352, 162), fill=(65, 45, 35, 255), width=10); save(im, folder, "eyebrows_surprised")
    im, d = layer(); d.line((158, 192, 220, 192), fill=(65, 45, 35, 255), width=10); d.line((290, 160, 352, 175), fill=(65, 45, 35, 255), width=10); save(im, folder, "eyebrows_thinking")
    # Arms and hands are drawn hanging straight down on the right, then mirrored for the left.
    im, d = layer(); d.rounded_rectangle((365, 360, 405, 530), 20, fill=color, outline=EDGE, width=6); upper = im
    im, d = layer(); d.rounded_rectangle((367, 505, 403, 640), 16, fill=color, outline=EDGE, width=6); d.rectangle((365, 625, 405, 645), fill=(255, 255, 255, 255), outline=EDGE, width=4); lower = im
    hands = {}
    im, d = layer(); d.ellipse((362, 632, 408, 692), fill=SKIN, outline=EDGE, width=5); hands["relaxed"] = im
    im, d = layer(); d.ellipse((355, 632, 415, 705), fill=SKIN, outline=EDGE, width=5); d.line((365, 690, 365, 715), fill=SKIN, width=8); d.line((385, 700, 385, 722), fill=SKIN, width=8); d.line((405, 690, 405, 715), fill=SKIN, width=8); hands["open"] = im
    im, d = layer(); d.ellipse((362, 632, 408, 685), fill=SKIN, outline=EDGE, width=5); d.rounded_rectangle((378, 680, 392, 745), 6, fill=SKIN, outline=EDGE, width=4); hands["point"] = im
    im, d = layer(); d.ellipse((364, 632, 406, 676), fill=(235, 185, 140, 255), outline=EDGE, width=6); hands["fist"] = im
    for side, mirror in (("R", False), ("L", True)):
        for name, image in [("arm_%s_upper" % side, upper), ("arm_%s_lower" % side, lower)] + [("hand_%s_%s" % (side, k), v) for k, v in hands.items()]:
            save(ImageOps.mirror(image) if mirror else image, folder, name)


def make_background(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    im=Image.new("RGBA",(1920,1080),(24,35,61,255)); d=ImageDraw.Draw(im)
    for y in range(0,1080,8):
        c=30+int(30*y/1080); d.rectangle((0,y,1920,y+8),fill=(c,45+c//2,80+c,255))
    d.ellipse((520,100,1400,980),fill=(50,74,107,255),outline=(90,125,165,255),width=12)
    save(im,folder,"bg_far")
    im=Image.new("RGBA",(1920,1080),(0,0,0,0)); d=ImageDraw.Draw(im)
    d.rectangle((0,800,1920,1080),fill=(30,34,50,255)); d.line((0,800,1920,800),fill=(115,154,196,255),width=8); save(im,folder,"bg_mid")
    im=Image.new("RGBA",(1920,1080),(0,0,0,0)); d=ImageDraw.Draw(im)
    for x in (100,1820): d.rounded_rectangle((x-25,120,x+25,600),20,fill=(245,199,112,90))
    save(im,folder,"lighting")


def main() -> None:
    for i, color in enumerate(COLORS, 1):
        make_character(ROOT / "assets" / "characters" / f"char_{i}", color)
        make_extended_layers(ROOT / "assets" / "characters" / f"char_{i}", color)
    make_background(ROOT / "assets" / "backgrounds")
    print("Generated original layered demo assets.")

if __name__ == "__main__": main()
