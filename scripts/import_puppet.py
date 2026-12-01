#!/usr/bin/env python
"""Convert an Adobe Character Animator .puppet (or its Illustrator .ai) into a rig character folder.

  python scripts/import_puppet.py Nelson.puppet --list                 # inspect layers and named groups
  python scripts/import_puppet.py Nelson.puppet --out assets/characters/char_1

Writes body/head/hair/eyes/eyebrows/mouth/arm/hand PNG layers on one artboard, a rig.json with
joint positions, and _preview_*.png rendered by the real rig. Needs the optional extra:
  pip install "ai-podcast-studio[puppet]"
The default selection matches Character Animator's stock "Nelson" puppet naming; for other puppets
use --list and pass your own selectors with --mapping (JSON: {"mouth_A": ["head/{head}/Mouths/+Mouth/M"], ...}).
Check the puppet's license before using or distributing its artwork.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from ai_podcast_studio import puppet_import as P
from ai_podcast_studio.animation import CharacterRig


def print_tree(node, indent: int = 0, max_depth: int = 6) -> None:
    """Layers and named groups with object counts (unnamed groups are skipped)."""
    pad = "  " * indent
    for item in node.items:
        if isinstance(item, P.Layer):
            direct = sum(1 for i in item.items if isinstance(i, P.Obj))
            print(f"{pad}[layer] {item.name}  ({'visible' if item.visible else 'hidden'}, {direct} direct objects)")
        elif isinstance(item, P.Group) and item.name:
            count = sum(1 for _ in P.iter_objects(item, include_hidden=True))
            print(f"{pad}[group] {item.name}  ({count} objects)")
        else:
            if isinstance(item, P.Group) and indent < max_depth:
                print_tree(item, indent, max_depth)
            continue
        if indent < max_depth:
            print_tree(item, indent + 1, max_depth)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Import a Character Animator puppet as rig layers.")
    p.add_argument("puppet", type=Path, help=".puppet package or Illustrator .ai file")
    p.add_argument("--out", type=Path, default=Path("assets/characters/char_1"))
    p.add_argument("--list", action="store_true", help="print the layer/group tree and exit")
    p.add_argument("--profile", choices=sorted(P.PROFILES), help="naming convention (default: auto-detect)")
    p.add_argument("--view", help="body view path, e.g. Puppet/+Front or +Boy/+Frontal (profile default)")
    p.add_argument("--head-view", help="head view for the main layers, e.g. +Frontal (profile default)")
    p.add_argument("--all-layers", action="store_true", help="also export every named layer/group as all_layers/*.png + index.json")
    p.add_argument("--no-views", action="store_true", help="do not export the turned head views")
    p.add_argument("--canvas", default="1024x768", help="artboard WxH (wider than tall leaves room for raised arms)")
    p.add_argument("--glasses", action="store_true", help="also export the puppet's glasses as accessory_front")
    p.add_argument("--mapping", type=Path, help="JSON file replacing the default layer selectors")
    args = p.parse_args(argv)
    try:
        root = P.parse_native(P.read_native(args.puppet))
        if args.list:
            print_tree(root)
            return 0
        canvas = tuple(int(v) for v in args.canvas.lower().split("x"))
        mapping = json.loads(args.mapping.read_text(encoding="utf-8")) if args.mapping else None
        report = P.export_character(root, args.out, canvas=canvas, profile=args.profile, view=args.view,
                                    head_view=args.head_view, glasses=args.glasses, mapping=mapping,
                                    all_layers=args.all_layers, export_views=not args.no_views)
    except (P.PuppetError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {len(report['written'])} layers + rig.json to {args.out}")
    if report["views"]:
        print("Head views:", report["views"])
    if report["all_layers"]:
        print(f"Exported {report['all_layers']} named parts to {args.out / 'all_layers'} (see index.json)")
    for warning in report["warnings"]:
        print("WARNING:", warning)
    rig = CharacterRig(args.out)
    shots = [("idle", {}), ("talk+happy", {"mouth": "D", "energy": 0.8, "expression": "happy"}),
             ("wave", {"gesture": "wave", "gesture_time": 1.0}), ("point", {"gesture": "point", "gesture_time": 1.0}),
             ("look right", {"look": 0.9, "listening": True}), ("look left", {"look": -0.9, "listening": True})]
    frames = []
    for label, kwargs in shots:
        frame = Image.new("RGBA", rig.canvas_size, (70, 85, 120, 255))
        frame.alpha_composite(rig.render(1.0, **kwargs))
        frames.append(frame.convert("RGB"))
    sheet = Image.new("RGB", (rig.canvas_size[0] * 3, rig.canvas_size[1] * 2))
    for i, frame in enumerate(frames):
        sheet.paste(frame, ((i % 3) * rig.canvas_size[0], (i // 3) * rig.canvas_size[1]))
    preview = args.out / "_preview_sheet.png"
    sheet.save(preview)
    print("Preview (idle, talk+happy, wave, point, look right, look left):", preview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
