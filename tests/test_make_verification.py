"""The explicit MLIR verification target must not pass without a verifier."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("make") and shutil.which("sh"), "requires Make and sh")
class MakeVerification(unittest.TestCase):
    def run_verification(self, tool, cwd):
        return subprocess.run(
            ["make", "verify-mlir", f"MLIR_OPT={tool}"], cwd=cwd,
            check=False, text=True, capture_output=True, timeout=15,
        )

    def test_missing_tool_is_a_failing_verification(self):
        with tempfile.TemporaryDirectory() as folder:
            tool = Path(folder) / "missing-mlir-opt"
            result = self.run_verification(tool, ROOT)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("mlir-opt", result.stderr)
        self.assertNotIn("All MLIR modules verified", result.stdout)

    def test_verification_runs_tool_and_propagates_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            shutil.copyfile(ROOT / "Makefile", cwd / "Makefile")
            (cwd / "mlir").mkdir()
            (cwd / "mlir" / "known.mlir").touch()
            tool = cwd / "fake-opt"
            for status in (0, 7):
                with self.subTest(verifier_status=status):
                    tool.write_text(
                        "#!/bin/sh\nprintf '%s\\n' \"$1\"\nexit " + str(status) + "\n",
                        encoding="utf-8",
                    )
                    tool.chmod(0o700)
                    result = self.run_verification(tool, cwd)
                    self.assertEqual(result.returncode == 0, status == 0, result.stderr)
                    self.assertIn("mlir/known.mlir", result.stdout)
                    self.assertEqual("All MLIR modules verified" in result.stdout, status == 0)
