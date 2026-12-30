"""
Unit tests for Gaussian and Laplacian multi-scale image pyramids.
Verifies dyadic decimation, expansion, and pyramid reconstruction accuracy.
"""
import unittest
import random
import struct
import time
import tracemalloc
from fovea.isp.pyramid import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    reconstruct_laplacian_pyramid, _pyr_down_single
)


def literal_down(image, width, height):
    """Independent literal original two-pass buffer, with exact tap order."""
    weights = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0]
    out_w, out_h = max(1, width // 2), max(1, height // 2)
    temp = [0.0] * (out_w * height)
    for y in range(height):
        for ox in range(out_w):
            value = 0.0
            for k in range(-2, 3):
                x = min(width - 1, max(0, 2 * ox + k))
                value += image[y * width + x] * weights[k + 2]
            temp[y * out_w + ox] = value
    result = [0.0] * (out_w * out_h)
    for ox in range(out_w):
        for oy in range(out_h):
            value = 0.0
            for k in range(-2, 3):
                y = min(height - 1, max(0, 2 * oy + k))
                value += temp[y * out_w + ox] * weights[k + 2]
            result[oy * out_w + ox] = value
    return result, out_w, out_h


def bits(values):
    return [struct.pack(">d", v) for v in values]


class TestPyramid(unittest.TestCase):
    def test_gaussian_pyramid_hierarchy(self):
        w, h = 64, 48
        img = [float((x + y) % 10) / 10.0 for y in range(h) for x in range(w)]
        pyr = build_gaussian_pyramid(img, w, h, levels=4)

        self.assertEqual(len(pyr), 4)
        self.assertEqual((pyr[0][1], pyr[0][2]), (64, 48))
        self.assertEqual((pyr[1][1], pyr[1][2]), (32, 24))
        self.assertEqual((pyr[2][1], pyr[2][2]), (16, 12))
        self.assertEqual((pyr[3][1], pyr[3][2]), (8, 6))

    def test_pyramids_keep_reducing_the_long_axis(self):
        for w, h, expected in (
            (1, 9, [(1, 9), (1, 4), (1, 2)]),
            (9, 1, [(9, 1), (4, 1), (2, 1)]),
            (2, 11, [(2, 11), (1, 5), (1, 2)]),
        ):
            with self.subTest(width=w, height=h):
                image = [float(i) / (w * h) for i in range(w * h)]
                gaussian = build_gaussian_pyramid(image, w, h, levels=10)
                self.assertEqual([(x, y) for _, x, y in gaussian], expected)
                lap = build_laplacian_pyramid(image, w, h, levels=10)
                self.assertEqual([(x, y) for _, x, y in lap], expected)
                reconstructed = reconstruct_laplacian_pyramid(lap)
                self.assertEqual(len(reconstructed), len(image))
                for actual, wanted in zip(reconstructed, image):
                    self.assertAlmostEqual(actual, wanted, places=12)

    def test_laplacian_pyramid_reconstruction(self):
        w, h = 32, 32
        img = [float((x * 3 + y * 7) % 256) / 255.0 for y in range(h) for x in range(w)]
        pyr = build_laplacian_pyramid(img, w, h, levels=3)
        reconstructed = reconstruct_laplacian_pyramid(pyr)

        self.assertEqual(len(reconstructed), len(img))
        # Reconstruction error across the image should be virtually identical
        max_err = max(abs(a - b) for a, b in zip(img, reconstructed))
        self.assertLess(max_err, 0.05)


    def test_rolling_pyramid_rows_match_literal_bits_and_reduce_peak(self):
        rng = random.Random(2135)
        checked = 0
        for width in (1, 2, 3, 4, 5, 9, 16):
            for height in (1, 2, 3, 4, 7, 11, 18):
                image = [rng.uniform(-10, 10) for _ in range(width * height)]
                image[0] = -0.0
                expected, ew, eh = literal_down(image, width, height)
                actual, aw, ah = _pyr_down_single(image, width, height)
                self.assertEqual((aw, ah), (ew, eh))
                self.assertEqual(bits(actual), bits(expected))
                checked += len(actual)
        width, height = 256, 192
        image = [rng.random() for _ in range(width * height)]
        expected = literal_down(image, width, height)
        actual = _pyr_down_single(image, width, height)
        self.assertEqual(bits(actual[0]), bits(expected[0]))

        def measured_peak(fn):
            tracemalloc.start()
            try:
                result = fn(image, width, height)
                _, peak = tracemalloc.get_traced_memory()
                self.assertEqual(len(result[0]), len(expected[0]))
                return peak
            finally:
                tracemalloc.stop()

        old_peak = measured_peak(literal_down)
        new_peak = measured_peak(_pyr_down_single)
        self.assertLess(new_peak, old_peak * 0.75)
        old_times, new_times = [], []
        for i in range(3):
            order = (literal_down, _pyr_down_single) if i % 2 == 0 else (_pyr_down_single, literal_down)
            for fn in order:
                start = time.perf_counter()
                result = fn(image, width, height)
                elapsed = (time.perf_counter() - start) * 1000
                (old_times if fn is literal_down else new_times).append(elapsed)
                self.assertEqual(bits(result[0]), bits(expected[0]))
        print(f"Gaussian rolling rows: {checked} edge-shape cells; {len(expected[0])} image cells; "
              f"traced peak {old_peak} -> {new_peak} bytes; isolated milliseconds "
              f"old={old_times} new={new_times}")

if __name__ == "__main__":
    unittest.main()
