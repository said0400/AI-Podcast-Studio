import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ai_podcast_studio import puppet_import as P

NATIVE = """%!PS-Adobe-3.0
%AI5_BeginLayer
1 1 1 1 0 0 0 7 128 128 128 0 50 0 Lb
(Puppet) Ln
0 AE
%AI5_BeginLayer
1 1 1 1 0 0 1 14 153 51 255 0 50 0 Lb
(+Front) Ln
0 AE
%AI5_BeginLayer
1 1 1 1 0 0 1 14 153 51 255 0 50 0 Lb
(body) Ln
0 AE
0 0 1 0 k
10 100 m
60 100 L
60 20 L
10 20 L
f
LB
%AI5_EndLayer--
%AI5_BeginLayer
1 1 1 1 0 0 1 14 153 51 255 0 50 0 Lb
(head) Ln
0 AE
u
0 0 0 0.95 k
20 160 m
50 160 L
50 120 L
20 120 L
f
U
/ArtDictionary :
/XMLUID : (_x2B_Mouth_12_) ; (AI10_ArtUID) ,
;
u
0.8 0 0 0 k
*u
30 150 m
44 150 L
44 135 L
30 135 L
f
33 147 m
41 147 L
41 138 L
33 138 L
f
*U
0 0 0 0 K
2 w
22 125 m
48 125 L
S
U
/ArtDictionary :
/XMLUID : (Ring_3_) ; (AI10_ArtUID) ,
;
LB
%AI5_EndLayer--
LB
%AI5_EndLayer--
%AI5_BeginLayer
0 1 1 1 0 0 0 7 128 128 128 0 50 0 Lb
(+Hidden) Ln
0 AE
0 0 0 1 k
0 0 m
5 0 L
5 5 L
f
LB
%AI5_EndLayer--
LB
%AI5_EndLayer--
"""


def test_parse_builds_layers_groups_names_and_visibility():
    root = P.parse_native(NATIVE)
    puppet = P.find_layer(root, ["Puppet"])
    assert [c.name for c in puppet.items if isinstance(c, P.Layer)] == ["+Front", "+Hidden"]
    assert not P.find_layer(root, ["Puppet", "+Hidden"]).visible
    head = P.find_layer(root, ["Puppet", "+Front", "head"])
    groups = [g for g in head.items if isinstance(g, P.Group)]
    assert [g.name for g in groups] == ["+Mouth", "Ring"]           # hex escape and counter suffix decoded
    assert P.decode_name("_x2B_Left_Eye_4_") == "+Left_Eye"
    assert [len(list(P.iter_objects(g))) for g in groups] == [1, 2]


def test_selectors_ignore_case_spaces_and_plus_and_report_available_names():
    root = P.parse_native(NATIVE)
    view = P.find_layer(root, ["Puppet", "+Front"])
    assert len(P.resolve(view, "head/mouth")) == 1
    assert len(P.resolve(view, "HEAD/ + mouth")) == 1
    assert len(P.resolve(view, "body/.")) == 1
    assert len(P.resolve(view, "head/Ring")) == 2                    # a compound path plus a stroke
    with pytest.raises(P.PuppetError, match="available here"):
        P.resolve(view, "head/Nose")


def test_color_filters_and_hex_cmyk_conversion():
    root = P.parse_native(NATIVE)
    view = P.find_layer(root, ["Puppet", "+Front"])
    dark = P.resolve(view, "head?dark")
    light = P.resolve(view, "head?light")
    assert len(dark) == 1 and len(light) == 2
    assert P.cmyk_to_rgb(0, 0, 0, 0) == (255, 255, 255)
    assert max(P.cmyk_to_rgb(0, 0, 0, 1)) < 60


def test_render_fills_even_odd_holes_and_strokes():
    root = P.parse_native(NATIVE)
    view = P.find_layer(root, ["Puppet", "+Front"])
    ring = P.resolve(view, "head/Ring")
    image = P.render_objects(ring, (0.0, 170.0, 80, 180), 1.0)       # 1 px per unit, y flipped
    pix = np.asarray(image)
    def at(x, y): return pix[int(170 - y), int(x)]
    assert at(31, 148)[3] >= 250 and at(31, 148)[2] > 200          # blue-ish outer ring
    assert at(37, 142)[3] == 0                                      # even-odd hole in the compound path
    assert at(35, 125)[3] > 0                                       # the stroke


def test_export_character_writes_layers_rig_json_with_headroom(tmp_path: Path):
    root = P.parse_native(NATIVE)
    mapping = {"body": ["body/."], "head": ["head/Ring"], "eyes_open": ["head/mouth"]}
    report = P.export_character(root, tmp_path, canvas=(400, 300), mapping=mapping)
    assert set(report["written"]) == {"body", "head", "eyes_open"}
    assert all(Image.open(tmp_path / f"{n}.png").size == (400, 300) for n in report["written"])
    rig = json.loads((tmp_path / "rig.json").read_text())
    assert "head" in rig["pivots"] and "hair" in rig["pivots"]
    alpha = np.asarray(Image.open(tmp_path / "body.png").getchannel("A"))
    rows = np.nonzero(alpha.max(axis=1))[0]
    assert rows.min() >= 0.1 * 300 and rows.max() <= 0.98 * 300     # top headroom for raised arms, bottom margin


def test_read_native_round_trip_from_a_puppet_zip(tmp_path: Path):
    pikepdf = pytest.importorskip("pikepdf")
    zstandard = pytest.importorskip("zstandard")
    payload = b"%AI24_ZStandard_Data" + zstandard.ZstdCompressor().compress(NATIVE.encode("latin-1"))
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(100, 100))
    third = len(payload) // 3 + 1
    private = pikepdf.Dictionary(NumBlock=3)
    for i in range(3):
        private[f"/AIPrivateData{i + 1}"] = pikepdf.Stream(pdf, payload[i * third:(i + 1) * third])
    pdf.pages[0].obj["/PieceInfo"] = pikepdf.Dictionary(Illustrator=pikepdf.Dictionary(Private=private))
    buffer = io.BytesIO()
    pdf.save(buffer)
    puppet = tmp_path / "Test.puppet"
    with zipfile.ZipFile(puppet, "w") as archive:
        archive.writestr("Ch Media/art.ai", buffer.getvalue())
        archive.writestr("Ch Data/other.bin", b"x")
    text = P.read_native(puppet)
    assert P.find_layer(P.parse_native(text), ["Puppet", "+Front", "body"])
    bad = tmp_path / "empty.puppet"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("readme.txt", "no artwork")
    with pytest.raises(P.PuppetError, match="No Illustrator"):
        P.read_native(bad)


GRADIENT_NATIVE = """%!PS-Adobe-3.0
%AI5_BeginGradient: (Fade)
(Fade) 0 2 Bd
0 0 0 0 1 1 1 2 1 6 50 0 Bs
0 0 0 0 0 0 1 2 0 6 50 100 Bs
%AI5_EndGradient
%AI5_BeginLayer
1 1 1 1 0 0 0 7 128 128 128 0 50 0 Lb
(+Boy) Ln
0 AE
u
u
0.2 0.4 0.6 0 0.8 0.2 0.1 Xa
0 1 0 0 0 Xy
10 10 m
60 10 L
60 60 L
10 60 L
f
0.5 0.2 0 0 Xy
0.8 0.8 0.0 0 0.1 0.9 0.2 Xa
70 10 m
120 10 L
120 60 L
70 60 L
f
0 1 0 0 0 Xy
Bb
1 (Fade) 0 0 0 1 1 0 0 -1 0 0 1 Bg
130 10 m
180 10 L
180 60 L
130 60 L
f
0 BB
U
/XMLUID : (swatches_4_) ; (AI10_ArtUID) ,
;
U
/XMLUID : (_x2B_Frontal_2_) ; (AI10_ArtUID) ,
;
LB
%AI5_EndLayer--
"""


def test_rgb_colors_opacity_and_gradients_are_parsed_and_rendered():
    root = P.parse_native(GRADIENT_NATIVE)
    frontal = P.find_node(root, "+Boy/+Frontal")
    objects = list(P.iter_objects(frontal))
    assert [o.opacity for o in objects] == [1.0, 0.5, 1.0]
    assert objects[0].fill == ("rgb", 0.8, 0.2, 0.1)
    assert objects[2].fill[0] == "grad" and objects[2].fill[1] == 0   # linear gradient with its stops
    stops = objects[2].fill[3]
    assert [round(s[0], 2) for s in stops] == [0.0, 1.0] and [round(s[2], 2) for s in stops] == [1.0, 0.0]
    image = np.asarray(P.render_objects(objects, (0.0, 70.0, 200, 80), 1.0))
    assert tuple(image[20, 30][:3]) == (204, 51, 26) and image[20, 30][3] >= 250     # opaque RGB fill
    assert 110 <= image[20, 95][3] <= 145                                           # 50% opacity
    left, right = image[20, 132][3], image[20, 178][3]
    assert left > 200 and right < 60                                                # gradient fades out across the object


HIERARCHY_NATIVE = """%!PS-Adobe-3.0
%AI5_BeginLayer
1 1 1 1 0 0 0 7 128 128 128 0 50 0 Lb
(+Boy) Ln
0 AE
u
u
u
0.3 0.3 0.8 0 0.2 0.2 0.8 Xa
20 20 m
80 20 L
80 150 L
20 150 L
f
U
/XMLUID : (torso_3_) ; (AI10_ArtUID) ,
;
U
/XMLUID : (Body_2_) ; (AI10_ArtUID) ,
;
u
u
u
u
0.9 0.7 0.5 0 0.9 0.7 0.5 Xa
30 160 m
70 160 L
70 200 L
30 200 L
f
U
/XMLUID : (face_9_) ; (AI10_ArtUID) ,
;
U
/XMLUID : (Face_8_) ; (AI10_ArtUID) ,
;
U
/XMLUID : (_x2B_Frontal_7_) ; (AI10_ArtUID) ,
;
U
/XMLUID : (Head_6_) ; (AI10_ArtUID) ,
;
U
/XMLUID : (_x2B_Frontal_5_) ; (AI10_ArtUID) ,
;
LB
%AI5_EndLayer--
"""


def test_profile_detection_and_export_with_all_layers_index(tmp_path: Path):
    root = P.parse_native(HIERARCHY_NATIVE)
    assert P.detect_profile(root) == "graphicmama"
    report = P.export_character(root, tmp_path, canvas=(400, 300), view="+Boy/+Frontal",
                                mapping={"body": ["Body/torso"], "head": ["Head/{head}/Face/face"]},
                                all_layers=True)
    assert set(report["written"]) == {"body", "head"}
    assert (tmp_path / "body.png").is_file() and (tmp_path / "head.png").is_file() and (tmp_path / "rig.json").is_file()
    index = json.loads((tmp_path / "all_layers" / "index.json").read_text())
    paths = {entry["path"] for entry in index}
    assert {"Body", "Body/torso", "Head/Frontal/Face", "Head/Frontal/Face/face"} <= paths
    assert all((tmp_path / "all_layers" / entry["file"]).is_file() for entry in index)
    assert report["all_layers"] == len(index)
