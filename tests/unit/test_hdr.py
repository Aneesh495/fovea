"""
Unit tests for multi-exposure HDR fusion.
"""
import unittest
import math
from fovea.io.synthetic import generate_exposure_bracket
from fovea.isp.hdr import fuse_exposure_brackets

class TestHDR(unittest.TestCase):
    def test_exposure_fusion_dynamic_range(self):
        w, h = 8, 8
        # High dynamic range scene with dark shadows and bright highlights
        base_scene = []
        for y in range(h):
            for x in range(w):
                val = 0.05 if x < 4 else 0.95
                base_scene.extend([val, val, val])

        brackets = generate_exposure_bracket(base_scene, w, h, ev_stops=[-2.0, 0.0, 2.0])
        fused = fuse_exposure_brackets(brackets, w, h)

        self.assertEqual(len(fused), w * h * 3)
        # Fused values should be well balanced in [0.0, 1.0]
        for v in fused:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

    def test_contrast_prefers_detail_and_can_be_disabled(self):
        def rgb(values):
            return [channel for value in values for channel in (value,) * 3]

        flat = rgb([0.2, 0.2, 0.2])
        detailed = rgb([0.2, 0.8, 0.2])
        weighted = fuse_exposure_brackets(
            [flat, detailed], 3, 1, w_saturation=0, w_exposedness=0
        )
        unweighted = fuse_exposure_brackets(
            [flat, detailed], 3, 1, w_contrast=0, w_saturation=0, w_exposedness=0
        )
        self.assertAlmostEqual(unweighted[3], 0.5)
        self.assertGreater(weighted[3], 0.79)
        self.assertGreater(fuse_exposure_brackets([flat, detailed], 3, 1)[3], 0.79)
        self.assertAlmostEqual(weighted[0], 0.2)
        self.assertAlmostEqual(weighted[6], 0.2)

    def test_flat_single_pixel_exposures_still_blend(self):
        out = fuse_exposure_brackets(
            [[0.2] * 3, [0.8] * 3], 1, 1, w_saturation=0, w_exposedness=0
        )
        for channel in out:
            self.assertAlmostEqual(channel, 0.5)

    def test_common_underflow_factor_cancels_in_normalized_fusion(self):
        # Single-pixel contrast is identical for all exposures. Its tiny
        # weight must cancel, not erase the exposure quality difference.
        weight = math.exp(-3.0 * (0.2 - 0.5) ** 2 / (2.0 * 0.2 ** 2))
        expected = (0.5 + 0.2 * weight) / (1.0 + weight)
        for exponent in (0.0, 30.0, 100.0):
            with self.subTest(exponent=exponent):
                fused = fuse_exposure_brackets(
                    [[0.5] * 3, [0.2] * 3], 1, 1,
                    w_contrast=exponent, w_saturation=0,
                    w_exposedness=1,
                )
                for channel in fused:
                    self.assertAlmostEqual(channel, expected, places=12)


if __name__ == "__main__":
    unittest.main()
