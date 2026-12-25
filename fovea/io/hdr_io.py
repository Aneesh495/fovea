"""
Radiance RGBE (.hdr) high dynamic range format reader and writer.
"""
import math
import os
from numbers import Integral
from typing import List, Tuple

def _float_to_rgbe(r: float, g: float, b: float) -> Tuple[int, int, int, int]:
    v = max(r, g, b)
    if v < 1e-32:
        return 0, 0, 0, 0
    m, e = math.frexp(v)
    v_norm = m * 256.0 / v
    re = min(255, max(0, int(r * v_norm)))
    ge = min(255, max(0, int(g * v_norm)))
    be = min(255, max(0, int(b * v_norm)))
    ee = min(255, max(0, int(e + 128)))
    return re, ge, be, ee

def _rgbe_to_float(r: int, g: int, b: int, e: int) -> Tuple[float, float, float]:
    if e == 0:
        return 0.0, 0.0, 0.0
    f = math.ldexp(1.0, e - (128 + 8))
    return r * f, g * f, b * f

def write_rgbe_hdr(
    filepath: str,
    width: int,
    height: int,
    rgb_floats: List[float]
):
    """Write an uncompressed Radiance RGBE file with exactly width × height pixels."""
    if any(isinstance(d, bool) or not isinstance(d, Integral) or d <= 0 for d in (width, height)):
        raise ValueError("RGBE output requires positive integer dimensions")
    expected_channels = int(width) * int(height) * 3
    if len(rgb_floats) != expected_channels:
        raise ValueError(f"RGBE output expected {expected_channels} RGB channels, got {len(rgb_floats)}")

    # RGBE has an eight-bit biased shared exponent. Reject values outside
    # its finite upper range before quantization or touching the output.
    maximum = math.ldexp(255.0, 119)
    for value in rgb_floats:
        try:
            finite = math.isfinite(value)
        except (TypeError, OverflowError) as error:
            raise ValueError("RGBE samples must be finite numeric values") from error
        if not finite:
            raise ValueError("RGBE samples must be finite numeric values")
        if value > maximum:
            raise ValueError("RGBE sample exceeds the representable upper range")

    header = (
        "#?RADIANCE\n"
        "FORMAT=32-bit_rle_rgbe\n"
        "EXPOSURE=1.0\n\n"
        f"-Y {height} +X {width}\n"
    ).encode("ascii")

    pixels = bytearray()
    for i in range(0, len(rgb_floats), 3):
        r, g, b = rgb_floats[i], rgb_floats[i+1], rgb_floats[i+2]
        re, ge, be, ee = _float_to_rgbe(r, g, b)
        pixels.extend((re, ge, be, ee))

    with open(filepath, "wb") as f:
        f.write(header)
        f.write(pixels)

def read_rgbe_hdr(filepath: str) -> Tuple[int, int, List[float]]:
    """Read a flat Radiance RGBE raster in top-to-bottom, left-to-right order."""
    with open(filepath, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Missing RGBE resolution line")
            fields = line.split()
            if fields and fields[0] in (b"-Y", b"+Y", b"-X", b"+X"):
                break

        if len(fields) != 4 or fields[0] != b"-Y" or fields[2] != b"+X":
            raise ValueError("Expected RGBE resolution in the form -Y height +X width")
        try:
            height = int(fields[1])
            width = int(fields[3])
        except ValueError as error:
            raise ValueError("RGBE dimensions must be integers") from error
        if width <= 0 or height <= 0:
            raise ValueError("RGBE dimensions must be positive")

        expected_bytes = width * height * 4
        available = os.fstat(f.fileno()).st_size - f.tell()
        if available < expected_bytes:
            raise ValueError(f"Incomplete RGBE raster: expected {expected_bytes} bytes, got {available}")
        raw = f.read(expected_bytes)
        if len(raw) != expected_bytes:
            raise ValueError(
                f"Incomplete RGBE raster: expected {expected_bytes} bytes, got {len(raw)}"
            )
        out = []
        for i in range(0, len(raw), 4):
            re, ge, be, ee = raw[i], raw[i+1], raw[i+2], raw[i+3]
            r, g, b = _rgbe_to_float(re, ge, be, ee)
            out.extend([r, g, b])

        return width, height, out
