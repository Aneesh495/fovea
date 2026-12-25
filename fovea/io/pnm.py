"""
Zero-dependency reader and writer for Netpbm PPM (P6/P3) and PFM (Portable Float Map).
"""
import math
import os
import struct
from typing import BinaryIO, List, Tuple

def write_ppm(
    filepath: str,
    width: int,
    height: int,
    rgb_data: List[float],
    max_val: int = 255,
    *,
    normalized: bool = False,
):
    """Write binary PPM samples, optionally scaling normalized RGB by Maxval."""
    if (type(width) is not int or type(height) is not int
            or width <= 0 or height <= 0 or len(rgb_data) != width * height * 3):
        raise ValueError("PPM requires positive dimensions and three samples per pixel")
    if type(max_val) is not int or not 1 <= max_val <= 65535:
        raise ValueError("PPM maximum sample value must be between 1 and 65535")
    header = f"P6\n{width} {height}\n{max_val}\n".encode("ascii")
    if any(not math.isfinite(v) for v in rgb_data):
        raise ValueError("PPM samples must be finite")
    # Clamp before scaling to avoid overflow for finite out-of-range samples.
    limit = 1 if normalized else max_val
    scale = max_val if normalized else 1
    clamped = [int(round(min(max(0, v), limit) * scale)) for v in rgb_data]
    if max_val <= 255:
        body = bytes(clamped)
    else:
        body = struct.pack(f">{len(clamped)}H", *clamped)

    with open(filepath, "wb") as f:
        f.write(header)
        f.write(body)

def _read_ppm_token(stream: BinaryIO) -> bytes:
    # Netpbm separates header fields by ASCII whitespace, not lines. Leave
    # everything after the delimiter that ends Maxval for the binary raster.
    first = stream.read(1)
    while first and (first.isspace() or first == b"#"):
        if first == b"#":
            stream.readline()
        first = stream.read(1)
    token = bytearray()
    while first and not first.isspace():
        token.extend(first)
        first = stream.read(1)
    if not token or not first:
        raise ValueError("Incomplete PPM header")
    return bytes(token)


def read_ppm(filepath: str) -> Tuple[int, int, List[float]]:
    """Reads binary PPM (P6) file into float RGB buffer."""
    with open(filepath, "rb") as f:
        magic = _read_ppm_token(f)
        if magic != b"P6":
            raise ValueError(f"Only binary P6 PPM supported, got {magic}")

        width = int(_read_ppm_token(f))
        height = int(_read_ppm_token(f))
        max_val = int(_read_ppm_token(f))
        if width <= 0 or height <= 0:
            raise ValueError("PPM dimensions must be positive")
        if not 1 <= max_val <= 65535:
            raise ValueError("PPM maximum sample value must be between 1 and 65535")

        expected = width * height * 3
        bytes_expected = expected if max_val <= 255 else expected * 2
        available = os.fstat(f.fileno()).st_size - f.tell()
        if available < bytes_expected:
            raise ValueError(f"Incomplete PPM raster: expected {bytes_expected} bytes, got {available}")
        raw = f.read(bytes_expected)
        if len(raw) != bytes_expected:
            raise ValueError(
                f"Incomplete PPM raster: expected {bytes_expected} bytes, got {len(raw)}"
            )
        samples = raw if max_val <= 255 else struct.unpack(f">{expected}H", raw)
        if max_val not in (255, 65535) and max(samples) > max_val:
            raise ValueError(f"PPM sample exceeds Maxval {max_val}")
        return width, height, [float(value) for value in samples]

def write_pfm(
    filepath: str,
    width: int,
    height: int,
    rgb_floats: List[float],
    scale: float = -1.0
):
    """Writes 32-bit floating point PFM (Portable Float Map) file for HDR imaging."""
    if (type(width) is not int or type(height) is not int
            or width <= 0 or height <= 0 or len(rgb_floats) != width * height * 3):
        raise ValueError("PFM requires positive dimensions and three samples per pixel")
    if not math.isfinite(scale) or scale == 0:
        raise ValueError("PFM scale must be finite and nonzero")
    endian = "<" if scale < 0 else ">"
    # "PF" for 3-channel color; scale sign indicates float byte order.
    header = f"PF\n{width} {height}\n{scale}\n".encode("ascii")
    
    # PFM stores rows from bottom to top, so invert scanlines
    inverted_data = []
    stride = width * 3
    for y in reversed(range(height)):
        row = rgb_floats[y * stride : (y + 1) * stride]
        inverted_data.extend(row)

    body = struct.pack(f"{endian}{len(inverted_data)}f", *inverted_data)
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(body)

def read_pfm(filepath: str) -> Tuple[int, int, List[float]]:
    """Reads 32-bit floating point PFM file."""
    with open(filepath, "rb") as f:
        line1 = f.readline().strip()
        if line1 != b"PF":
            raise ValueError("Only 3-channel color PFM supported")

        line2 = f.readline()
        while line2.startswith(b"#"):
            line2 = f.readline()
        dims = line2.split()
        if len(dims) != 2:
            raise ValueError("PFM dimension line must contain width and height")
        width, height = map(int, dims)
        if width <= 0 or height <= 0:
            raise ValueError("PFM dimensions must be positive")

        line3 = f.readline().strip()
        scale = float(line3)
        if not math.isfinite(scale) or scale == 0:
            raise ValueError("PFM scale must be finite and nonzero")
        endian = "<" if scale < 0 else ">"

        expected = width * height * 3
        byte_count = expected * 4
        available = os.fstat(f.fileno()).st_size - f.tell()
        if available < byte_count:
            raise ValueError(f"Incomplete PFM raster: expected {byte_count} bytes, got {available}")
        raw = f.read(byte_count)
        if len(raw) != byte_count:
            raise ValueError(
                f"Incomplete PFM raster: expected {byte_count} bytes, got {len(raw)}"
            )
        floats = list(struct.unpack(f"{endian}{expected}f", raw))

        # Invert scanlines back to top-to-bottom
        out_data = [0.0] * expected
        stride = width * 3
        for y in range(height):
            inv_y = height - 1 - y
            out_data[y * stride : (y + 1) * stride] = floats[inv_y * stride : (inv_y + 1) * stride]

        return width, height, out_data
