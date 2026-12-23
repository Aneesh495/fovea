"""
Unit tests for raw Bayer, PPM, PFM, and RGBE HDR serializers.
Verifies lossless binary round-trips across bit depths and formats.
"""
import os
import tempfile
import unittest
from fovea.io.raw import RawBayerImage, write_raw_bayer, read_raw_bayer
from fovea.io.pnm import write_ppm, read_ppm, write_pfm, read_pfm
from fovea.io.hdr_io import write_rgbe_hdr, read_rgbe_hdr

class TestImageIO(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_raw_bayer_roundtrip_12bit(self):
        """Test 12-bit Raw Bayer round-trip with metadata preservation."""
        w, h = 64, 48
        data = [(x * 17 + y * 31) % 4096 for y in range(h) for x in range(w)]
        img = RawBayerImage(
            width=w,
            height=h,
            cfa_pattern="RGGB",
            bit_depth=12,
            black_level=64.0,
            white_level=4095.0,
            data=[float(v) for v in data]
        )
        path = os.path.join(self.temp_dir, "test12.fraw")
        write_raw_bayer(img, path)

        loaded = read_raw_bayer(path)
        self.assertEqual(loaded.width, w)
        self.assertEqual(loaded.height, h)
        self.assertEqual(loaded.cfa_pattern, "RGGB")
        self.assertEqual(loaded.bit_depth, 12)
        self.assertAlmostEqual(loaded.black_level, 64.0)
        self.assertAlmostEqual(loaded.white_level, 4095.0)
        self.assertEqual(len(loaded.data), w * h)
        for original, restored in zip(data, loaded.data):
            self.assertEqual(original, int(restored))

    def test_raw_reader_rejects_samples_exceeding_declared_bit_depth(self):
        import struct
        path = os.path.join(self.temp_dir, "out-of-range.fraw")
        for depth in (8, 10, 12, 14):
            with self.subTest(depth=depth):
                maximum = (1 << depth) - 1
                image = RawBayerImage(1, 1, bit_depth=depth, data=[float(maximum)])
                write_raw_bayer(image, path)
                self.assertEqual(read_raw_bayer(path).data, [float(maximum)])
                with open(path, "r+b") as handle:
                    handle.seek(32)
                    handle.write(struct.pack("<H", maximum + 1))
                with self.assertRaisesRegex(ValueError, "sample exceeds declared bit depth"):
                    read_raw_bayer(path)

    def test_raw_invalid_bit_depth_is_rejected_before_payload_read(self):
        import struct
        path = os.path.join(self.temp_dir, "invalid-depth.fraw")
        header = b"FOVEARAW" + struct.pack("<IIH4sff", 1, 1, 9, b"RGGB", 0.0, 511.0)
        with open(path, "wb") as handle:
            handle.write(header.ljust(32, b"\x00"))
        with self.assertRaisesRegex(ValueError, "Unsupported bit depth"):
            read_raw_bayer(path)

    def test_raw_bayer_constructor_checks_shape_of_supplied_pixels(self):
        for count in (0, 3, 5):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "expected 4 pixels"):
                RawBayerImage(width=2, height=2, data=[7.0] * count)
        self.assertEqual(RawBayerImage(width=2, height=2).data, [0.0] * 4)
        self.assertEqual(RawBayerImage(width=2, height=2, data=[7.0] * 4).data, [7.0] * 4)

    def test_raw_bayer_writer_preserves_existing_file_if_pixel_count_is_wrong(self):
        path = os.path.join(self.temp_dir, "existing.fraw")
        original = RawBayerImage(width=2, height=2, data=[1.0, 2.0, 3.0, 4.0])
        write_raw_bayer(original, path)

        for count in (3, 5):
            with self.subTest(count=count):
                # A caller can edit the public pixel list after construction.
                invalid = RawBayerImage(width=2, height=2)
                invalid.data[:] = [7.0] * count
                with self.assertRaisesRegex(ValueError, "expected 4 pixels"):
                    write_raw_bayer(invalid, path)
                self.assertEqual(read_raw_bayer(path).data, original.data)

    def test_ppm_rejects_out_of_range_samples_without_scaling_valid_samples(self):
        import struct
        path = os.path.join(self.temp_dir, "submax.ppm")
        for maximum, invalid in ((100, bytes((10, 100, 101))),
                                 (1023, struct.pack(">3H", 10, 1023, 1024))):
            with self.subTest(maximum=maximum):
                with open(path, "wb") as out:
                    out.write(f"P6\n1 1\n{maximum}\n".encode("ascii") + invalid)
                with self.assertRaisesRegex(ValueError, "sample exceeds Maxval"):
                    read_ppm(path)
        with open(path, "wb") as out:
            out.write(b"P6\n1 1\n100\n" + bytes((10, 35, 100)))
        self.assertEqual(read_ppm(path), (1, 1, [10.0, 35.0, 100.0]))

    def test_ppm_roundtrip_8bit(self):
        """Test 8-bit binary PPM round-trip."""
        w, h = 16, 16
        data = [float((i * 7) % 256) for i in range(w * h * 3)]
        path = os.path.join(self.temp_dir, "test.ppm")
        write_ppm(path, w, h, data, max_val=255)

        rw, rh, rdata = read_ppm(path)
        self.assertEqual(rw, w)
        self.assertEqual(rh, h)
        for o, r in zip(data, rdata):
            self.assertEqual(int(o), int(r))

    def test_ppm_normalized_samples_scale_to_declared_maxval(self):
        path = os.path.join(self.temp_dir, "normalized.ppm")
        for maximum, midpoint in ((255, 128), (1023, 512)):
            with self.subTest(maximum=maximum):
                write_ppm(path, 1, 1, [0.0, 0.5, 1.0], max_val=maximum, normalized=True)
                self.assertEqual(read_ppm(path), (1, 1, [0.0, float(midpoint), float(maximum)]))

    def test_ppm_reads_whitespace_delimited_header_without_eating_pixels(self):
        path = os.path.join(self.temp_dir, "layout.ppm")
        for header, raster, expected in (
            (b"P6 1 1 255 ", bytes((32, 35, 10)), [32.0, 35.0, 10.0]),
            (b"P6\n1 # width\n1 1023\n", b"\x00\x23\x01\x00\x03\xff", [35.0, 256.0, 1023.0]),
        ):
            with self.subTest(header=header):
                with open(path, "wb") as image:
                    image.write(header + raster)
                self.assertEqual(read_ppm(path), (1, 1, expected))

    def test_ppm_rejects_short_raster_at_either_sample_width(self):
        path = os.path.join(self.temp_dir, "partial.ppm")
        for max_val, raster in ((255, bytes((7, 8))), (1023, bytes((0, 7, 0, 8, 0)))):
            with self.subTest(max_val=max_val):
                with open(path, "wb") as image:
                    image.write(f"P6 1 1 {max_val} ".encode("ascii") + raster)
                with self.assertRaisesRegex(ValueError, "Incomplete PPM raster"):
                    read_ppm(path)

    def test_ppm_rejects_invalid_geometry_or_scale(self):
        path = os.path.join(self.temp_dir, "invalid.ppm")
        for header, message in (
            (b"P6 0 1 255 ", "PPM dimensions must be positive"),
            (b"P6 1 1 0 ", "PPM maximum sample value"),
        ):
            with self.subTest(header=header):
                with open(path, "wb") as image:
                    image.write(header + bytes((1, 2, 3)))
                with self.assertRaisesRegex(ValueError, message):
                    read_ppm(path)

    def test_pfm_rejects_incomplete_and_invalid_images(self):
        path = os.path.join(self.temp_dir, "invalid.pfm")
        for payload, message in (
            (b"PF\n1 1\n-1\n" + b"\x00" * 8, "Incomplete PFM raster"),
            (b"PF\n0 1\n-1\n", "PFM dimensions must be positive"),
            (b"PF\n1\n-1\n", "PFM dimension line"),
            (b"PF\n1 1\n0\n" + b"\x00" * 12, "PFM scale must be finite and nonzero"),
            (b"PF\n1 1\nnan\n" + b"\x00" * 12, "PFM scale must be finite and nonzero"),
        ):
            with self.subTest(payload=payload):
                with open(path, "wb") as image:
                    image.write(payload)
                with self.assertRaisesRegex(ValueError, message):
                    read_pfm(path)

    def test_pfm_hdr_roundtrip(self):
        """Test 32-bit floating point PFM round-trip."""
        w, h = 8, 8
        data = [float(i * 1.5 + 0.125) for i in range(w * h * 3)]
        path = os.path.join(self.temp_dir, "test.pfm")
        write_pfm(path, w, h, data)

        rw, rh, rdata = read_pfm(path)
        self.assertEqual(rw, w)
        self.assertEqual(rh, h)
        for o, r in zip(data, rdata):
            self.assertAlmostEqual(o, r, places=4)

    def test_rgbe_hdr_rejects_incomplete_pixels(self):
        path = os.path.join(self.temp_dir, "partial.hdr")
        header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n"
        pixel = bytes((128, 64, 32, 129))
        for raster in (pixel, pixel + pixel[:-1]):
            with self.subTest(length=len(raster)):
                with open(path, "wb") as image:
                    image.write(header + raster)
                with self.assertRaisesRegex(ValueError, "Incomplete RGBE raster"):
                    read_rgbe_hdr(path)

    def test_rgbe_hdr_rejects_missing_or_unsupported_resolution(self):
        path = os.path.join(self.temp_dir, "resolution.hdr")
        header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n"
        pixel = bytes((128, 64, 32, 129))
        for resolution, message in (
            (b"", "Missing RGBE resolution"),
            (b"-Y 1\n", "Expected RGBE resolution"),
            (b"-Y 1 -X 1\n", "Expected RGBE resolution"),
            (b"-Y 0 +X 1\n", "RGBE dimensions must be positive"),
        ):
            with self.subTest(resolution=resolution):
                with open(path, "wb") as image:
                    image.write(header + resolution + (pixel if resolution else b""))
                with self.assertRaisesRegex(ValueError, message):
                    read_rgbe_hdr(path)

    def test_rgbe_hdr_roundtrip(self):
        """Test Radiance RGBE round-trip."""
        w, h = 4, 4
        data = [1.0, 0.5, 0.25, 10.0, 50.0, 100.0] * 8
        path = os.path.join(self.temp_dir, "test.hdr")
        write_rgbe_hdr(path, w, h, data)

        rw, rh, rdata = read_rgbe_hdr(path)
        self.assertEqual(rw, w)
        self.assertEqual(rh, h)
        for o, r in zip(data, rdata):
            # RGBE has 8-bit mantissa, relative error should be < 1%
            if o > 1e-4:
                rel_err = abs(o - r) / o
                self.assertLess(rel_err, 0.02)

if __name__ == "__main__":
    unittest.main()


class TestBayerPixelCoordinates(unittest.TestCase):
    def test_coordinates_do_not_wrap_into_adjacent_rows(self):
        image = RawBayerImage(2, 2, data=[10.0, 20.0, 30.0, 40.0])
        for x, y in [(-1, 0), (2, 0), (0, -1), (0, 2)]:
            with self.assertRaises(IndexError):
                image.get_pixel(x, y)
            with self.assertRaises(IndexError):
                image.set_pixel(x, y, 99.0)
        self.assertEqual(image.data, [10.0, 20.0, 30.0, 40.0])
        image.set_pixel(1, 1, 50.0)
        self.assertEqual(image.get_pixel(1, 1), 50.0)


class TestOversizedRasterHeaders(unittest.TestCase):
    def test_declared_size_larger_than_file_is_rejected_before_allocating(self):
        import struct
        from pathlib import Path
        n = 4294967295
        cases = [
            (read_ppm, f"P6\n{n} {n}\n255\n".encode(), "Incomplete PPM raster"),
            (read_pfm, f"PF\n{n} {n}\n-1\n".encode(), "Incomplete PFM raster"),
            (read_rgbe_hdr, f"#?RADIANCE\n\n-Y {n} +X {n}\n".encode(), "Incomplete RGBE raster"),
            (read_raw_bayer, (b"FOVEARAW" + struct.pack("<IIH4sff", n, n, 12, b"RGGB", 0, 4095)).ljust(32, b"\x00"),
             "Truncated raw pixel payload"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "oversized"
            for reader, payload, message in cases:
                with self.subTest(reader=reader.__name__):
                    path.write_bytes(payload)
                    with self.assertRaisesRegex(ValueError, message):
                        reader(str(path))
