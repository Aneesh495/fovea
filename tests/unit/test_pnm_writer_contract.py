"""Serialization must not write unreadable noninteger image headers."""
import tempfile
from pathlib import Path
import unittest

from fovea.io.pnm import write_ppm, read_ppm, write_pfm


class WriterContractTests(unittest.TestCase):
    def test_invalid_dimensions_or_maxval_leave_old_image_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image"
            for writer in (write_ppm, write_pfm):
                for width, height in ((1., 1), (1, 1.), (True, 1), (1, False)):
                    with self.subTest(writer=writer.__name__, width=width, height=height):
                        path.write_bytes(b"old")
                        with self.assertRaises(ValueError):
                            writer(path, width, height, [0., 0., 0.])
                        self.assertEqual(path.read_bytes(), b"old")
            for maximum in (255., True):
                path.write_bytes(b"old")
                with self.assertRaises(ValueError):
                    write_ppm(path, 1, 1, [0., 0., 0.], max_val=maximum)
                self.assertEqual(path.read_bytes(), b"old")

    def test_saturate_before_normalized_scale_and_reject_nonfinite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.ppm"
            write_ppm(path, 1, 1, [1e308, -1e308, .5], normalized=True, max_val=1023)
            self.assertEqual(read_ppm(path), (1, 1, [1023., 0., 512.]))
            before = path.read_bytes()
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.assertRaises(ValueError):
                    write_ppm(path, 1, 1, [0., value, 0.], normalized=True)
                self.assertEqual(path.read_bytes(), before)
