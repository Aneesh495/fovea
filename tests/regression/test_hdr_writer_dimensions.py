import tempfile
import unittest
from pathlib import Path

from fovea.io.hdr_io import read_rgbe_hdr, write_rgbe_hdr


class HDRWriterDimensionsTest(unittest.TestCase):
    def test_invalid_shape_preserves_existing_output(self):
        cases = [
            (0, 1, [], "positive integer dimensions"),
            (1, -1, [], "positive integer dimensions"),
            (1.5, 1, [], "positive integer dimensions"),
            (1, 1, [1.0, 0.5], "expected 3 RGB channels"),
            (2, 1, [1.0, 0.5, 0.25], "expected 6 RGB channels"),
            (1, 1, [1.0, 0.5, 0.25] * 2, "expected 3 RGB channels"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "existing.hdr"
            for width, height, pixels, error in cases:
                with self.subTest(width=width, height=height, channels=len(pixels)):
                    target.write_bytes(b"preserve this")
                    with self.assertRaisesRegex(ValueError, error):
                        write_rgbe_hdr(target, width, height, pixels)
                    self.assertEqual(target.read_bytes(), b"preserve this")

    def test_valid_shape_round_trips_all_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "valid.hdr"
            pixels = [1.0, 0.5, 0.25, 4.0, 2.0, 1.0]
            write_rgbe_hdr(target, 2, 1, pixels)
            self.assertEqual(read_rgbe_hdr(target), (2, 1, pixels))

    def test_nonfinite_or_overrange_samples_preserve_existing_output(self):
        import math
        limit = math.ldexp(255.0, 119)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "existing.hdr"
            for value in (float("nan"), float("inf"), -float("inf"), math.nextafter(limit, math.inf), 1e100):
                for channel in range(3):
                    with self.subTest(value=value, channel=channel):
                        target.write_bytes(b"preserve this")
                        pixels = [1.0, 0.5, 0.25]
                        pixels[channel] = value
                        with self.assertRaisesRegex(ValueError, "RGBE sample"):
                            write_rgbe_hdr(target, 1, 1, pixels)
                        self.assertEqual(target.read_bytes(), b"preserve this")
            write_rgbe_hdr(target, 1, 1, [limit, limit/2, 0.0])
            width, height, pixels = read_rgbe_hdr(target)
            self.assertEqual((width, height), (1, 1))
            self.assertEqual(pixels[0], limit)
            self.assertEqual(pixels[2], 0.0)
