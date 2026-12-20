import contextlib
import io
from importlib import import_module
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

cli = import_module("fovea.cli.main")


class DemoPPM(unittest.TestCase):
    def test_demo_quantizes_normalized_rgb_to_eight_bit_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.ppm"
            with (
                patch.object(cli, "generate_color_checker_chart"),
                patch.object(cli, "bayer_mosaic"),
                patch.object(cli, "add_sensor_noise"),
                patch.object(cli, "ISPPipeline") as pipeline,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                pipeline.return_value.process.return_value = [0.0, 0.5, 1.0] * (720 * 480)
                cli.main(["demo", "-o", str(path)])
            header, width_height, maximum, raster = path.read_bytes().split(b"\n", 3)
            self.assertEqual((header, width_height, maximum), (b"P6", b"720 480", b"255"))
            self.assertEqual(len(raster), 720 * 480 * 3)
            self.assertEqual(raster[:3], bytes([0, 128, 255]))
