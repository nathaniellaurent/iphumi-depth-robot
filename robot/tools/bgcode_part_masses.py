#!/usr/bin/env python3
"""How much filament each printed part takes, read from a PrusaSlicer .bgcode file.

The slicer's own "filament used" is one total for the whole bed, supports and brim included.
This reads the toolpaths instead and adds up the extruded filament per object and per feature
(perimeter, infill, support, brim...), so a part's mass is what stays on it after the supports
and brim come off.

    python3 tools/bgcode_part_masses.py CAD_Files/TPU_grippers2.bgcode

Needs the file to have been sliced with object labels (PrusaSlicer's default, "firmware" style:
M486).  No dependencies beyond the standard library.

Format notes (github.com/prusa3d/libbgcode, doc/specifications.md): a 10-byte file header, then
blocks.  G-code blocks here are heatshrink-compressed (window 2^12, lookahead 2^4) MeatPack text.
"""

from __future__ import annotations

import argparse
import math
import re
import struct
import sys
import zlib
from collections import defaultdict
from typing import Dict, Iterator, List, Tuple

GCODE, SLICER_META, PRINT_META, THUMBNAIL = 1, 2, 4, 5
# Features that are thrown away after printing.
WASTE = ("Support material", "Support material interface", "Skirt/Brim", "Skirt", "Brim", "Wipe tower", "Custom")


def blocks(raw: bytes) -> Iterator[Tuple[int, int, bytes, int]]:
    """Yield (type, compression, payload, uncompressed size) for every block in a .bgcode file."""
    if raw[:4] != b"GCDE":
        raise ValueError("not a binary G-code file")
    checksum = struct.unpack("<H", raw[8:10])[0]
    p = 10
    while p < len(raw):
        kind, compression, size = struct.unpack("<HHI", raw[p : p + 8])
        p += 8
        stored = size
        if compression:
            stored = struct.unpack("<I", raw[p : p + 4])[0]
            p += 4
        p += 6 if kind == THUMBNAIL else 2  # block parameters
        yield kind, compression, raw[p : p + stored], size
        p += stored + (4 if checksum else 0)


def heatshrink(data: bytes, size: int, window_bits: int, lookahead_bits: int) -> bytes:
    """Decompress one heatshrink stream.  Tag bit 1 = a literal byte, 0 = copy from earlier output."""
    bits = bin(int.from_bytes(data, "big"))[2:].zfill(len(data) * 8)
    out = bytearray()
    p, n = 0, len(bits)
    back = window_bits + lookahead_bits
    while len(out) < size and p < n:
        if bits[p] == "1":
            if p + 9 > n:
                break
            out.append(int(bits[p + 1 : p + 9], 2))
            p += 9
        else:
            if p + 1 + back > n:
                break
            offset = int(bits[p + 1 : p + 1 + window_bits], 2) + 1
            count = int(bits[p + 1 + window_bits : p + 1 + back], 2) + 1
            p += 1 + back
            start = len(out) - offset
            for i in range(count):  # may overlap its own output, so byte by byte
                out.append(out[start + i])
    return bytes(out[:size])


def meatpack(data: bytes) -> str:
    """Undo MeatPack: two characters of "0123456789. \\nGX" per byte, 0xF nibble = a full byte follows."""
    table = "0123456789. \nGX"
    out: List[str] = []
    packing = no_spaces = False
    pending_full = 0  # full bytes still owed to the output
    held = ""  # a packed second character waiting for the full first one
    signal = 0
    command = False

    def take(c: int) -> None:
        nonlocal pending_full, held
        if not packing:
            out.append(chr(c))
            return
        if pending_full:
            out.append(chr(c))
            if held:
                out.append(held)
                held = ""
            pending_full -= 1
            return
        lo, hi = c & 0xF, c >> 4
        char = lambda nib: "E" if (nib == 11 and no_spaces) else table[nib]  # noqa: E731
        if lo == 0xF:
            pending_full += 1
            if hi == 0xF:
                pending_full += 1
            else:
                held = char(hi)
        else:
            out.append(char(lo))
            if char(lo) != "\n":
                if hi == 0xF:
                    pending_full += 1
                else:
                    out.append(char(hi))

    for c in data:
        if command:
            command = False
            if c == 251:
                packing = True
            elif c in (250, 249):
                packing = False
            elif c == 247:
                no_spaces = True
            elif c == 246:
                no_spaces = False
            continue
        if c == 0xFF:
            if signal:
                command, signal = True, 0
            else:
                signal = 1
            continue
        if signal:
            take(0xFF)
            signal = 0
        take(c)
    return "".join(out)


def read(path: str) -> Tuple[str, Dict[str, str], Dict[str, str]]:
    """The file's G-code text, its slicer settings and its print totals."""
    gcode: List[str] = []
    settings: Dict[str, str] = {}
    totals: Dict[str, str] = {}
    with open(path, "rb") as f:
        raw = f.read()
    for kind, compression, payload, size in blocks(raw):
        if kind == GCODE:
            if compression == 1:
                payload = zlib.decompress(payload)
            elif compression in (2, 3):
                payload = heatshrink(payload, size, 11 if compression == 2 else 12, 4)
            gcode.append(meatpack(payload))
        elif kind in (SLICER_META, PRINT_META):
            text = (zlib.decompress(payload) if compression == 1 else payload).decode("utf-8", "replace")
            target = settings if kind == SLICER_META else totals
            for line in text.splitlines():
                key, _, value = line.partition("=")
                target[key.strip()] = value.strip()
    return "".join(gcode), settings, totals


WORD = re.compile(r"([A-Z])\s*(-?\d*\.?\d+)")


def filament_by_object(gcode: str) -> Dict[str, Dict[str, float]]:
    """Millimetres of filament laid down, as {object name: {feature: mm}}.

    Counts only moves that travel in XY while extruding, so retractions and their refills
    (which cancel) are left out.  Objects are the M486 labels; "(none)" is anything printed
    outside an object, such as the purge line.
    """
    used: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    names: Dict[int, str] = {}
    current, feature = -1, "Custom"
    relative = True
    last_e = 0.0
    for line in gcode.split("\n"):
        if line.startswith(";TYPE:"):
            feature = line[6:].strip()
            continue
        code, _, comment = line.partition(";")
        code = code.strip()
        if not code:
            continue
        if code.startswith("M486"):
            label = re.match(r"M486\s*A\s*(.*)", code)
            if label:
                names[current] = label.group(1).strip()
            else:
                index = re.match(r"M486\s*S\s*(-?\d+)", code)
                if index:
                    current = int(index.group(1))
            continue
        if code.startswith("M83"):
            relative = True
        elif code.startswith("M82"):
            relative = False
        elif code.startswith("G92"):
            words = dict(WORD.findall(code[3:]))
            if "E" in words:
                last_e = float(words["E"])
        elif re.match(r"G[0123](?!\d)", code):
            words = dict(WORD.findall(code[2:]))
            if "E" not in words:
                continue
            e = float(words["E"])
            delta = e if relative else e - last_e
            last_e = e
            if delta > 0 and ("X" in words or "Y" in words):
                used[current][feature] += delta
    out: Dict[str, Dict[str, float]] = {}
    for i in sorted(used):
        name = names.get(i, "(none)" if i < 0 else f"object {i}")
        copies = sum(1 for other in out if other == name or other.startswith(name + " #"))
        out[name if not copies else f"{name} #{copies + 1}"] = dict(used[i])  # two copies of one part share a name
    return out


def part_masses(path: str) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str], Dict[str, str]]:
    """Grams per object and feature, plus the slicer settings and totals."""
    gcode, settings, totals = read(path)
    diameter = float(settings.get("filament_diameter", "1.75").split(",")[0])
    density = float(settings.get("filament_density", "1.24").split(",")[0])
    grams_per_mm = math.pi * (diameter / 2) ** 2 * density * 1e-3
    grams = {
        name: {feature: mm * grams_per_mm for feature, mm in features.items()}
        for name, features in filament_by_object(gcode).items()
    }
    return grams, settings, totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--features", action="store_true", help="also list each feature's share")
    args = parser.parse_args()
    for path in args.files:
        grams, settings, totals = part_masses(path)
        print(f"\n{path}")
        print(
            f"  {settings.get('filament_type', '?')}, density {settings.get('filament_density', '?')} g/cm³, "
            f"infill {settings.get('fill_density', '?')} {settings.get('fill_pattern', '')}, "
            f"{settings.get('perimeters', '?')} perimeters, layer {settings.get('layer_height', '?')} mm"
        )
        total = 0.0
        for name, features in sorted(grams.items()):
            part = sum(g for f, g in features.items() if f not in WASTE)
            waste = sum(g for f, g in features.items() if f in WASTE)
            total += part + waste
            print(f"  {name:<34} part {part:7.2f} g    supports, brim, purge {waste:6.2f} g")
            if args.features:
                for feature, g in sorted(features.items(), key=lambda kv: -kv[1]):
                    print(f"      {feature:<30} {g:7.2f} g")
        print(f"  sum {total:.2f} g; the slicer reports {totals.get('filament used [g]', '?')} g")
    return 0


if __name__ == "__main__":
    sys.exit(main())
