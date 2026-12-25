import math
import unittest

from fovea.io.quality import regional_rmse


class RegionalQualityExtremes(unittest.TestCase):
    def test_large_and_small_finite_errors(self):
        for amplitude in (1e200, 1e-200):
            with self.subTest(amplitude=amplitude):
                result = regional_rmse(3, 1, [0.]*9, [0.]*6+[amplitude]*3, 2)
                self.assertTrue(math.isclose(result["pooled_rmse"], amplitude/math.sqrt(3), rel_tol=1e-14, abs_tol=0))
                self.assertTrue(math.isclose(result["balanced_tile_rmse"], amplitude/math.sqrt(2), rel_tol=1e-14, abs_tol=0))
                self.assertEqual(result["worst_tile"]["rmse"], amplitude)

    def test_overflowing_difference_can_have_representable_rms(self):
        # Two 2e308 differences over 12 samples are still representable in RMS.
        result = regional_rmse(4, 1, [-1e308,-1e308]+[0.]*10, [1e308,1e308]+[0.]*10, 4)
        self.assertTrue(math.isclose(result["pooled_rmse"], (1e308/math.sqrt(6))*2, rel_tol=1e-14))
        with self.assertRaisesRegex(ValueError, "representable"):
            regional_rmse(1, 1, [-1e308]*3, [1e308]*3, 1)

    def test_smallest_subnormal_equal_errors_survive(self):
        value = math.ulp(0.)
        result = regional_rmse(2, 1, [0.]*6, [value]*6, 1)
        self.assertEqual(result["pooled_rmse"], value)
        self.assertEqual(result["balanced_tile_rmse"], value)
