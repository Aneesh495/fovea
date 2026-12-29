"""
Integration tests for MLIR JIT compilation and dynamic execution.
Verifies that lowered MLIR kernels compile to native machine code libraries.
"""
import os
import ctypes
from pathlib import Path
import unittest
from fovea.compiler.jit import MLIRJITEngine
from fovea.compiler.lowering import generate_vectorized_white_balance

class TestJITExecution(unittest.TestCase):
    def test_jit_compile_vector_kernel(self):
        engine = MLIRJITEngine(opt_level="-O2")
        src = generate_vectorized_white_balance(1024, vector_width=8)
        dylib_path = engine.compile_module_to_dylib(src)

        try:
            self.assertTrue(os.path.exists(dylib_path))
            self.assertGreater(os.path.getsize(dylib_path), 0)
        finally:
            if os.path.exists(dylib_path):
                os.remove(dylib_path)

    def test_aces_native_extreme_finite_highlights(self):
        root = Path(__file__).resolve().parents[2]
        source = (root / "mlir/kernels/tone_mapping_aces.mlir").read_text()
        # Request the standard memref C interface on the actual kernel.
        signature = "%ldr_out: memref<?x?x3xf32>) {"
        self.assertIn(signature, source)
        source = source.replace(signature, signature[:-1] + "attributes {llvm.emit_c_interface} {", 1)
        engine = MLIRJITEngine(opt_level="-O2")
        library = engine.compile_module_to_dylib(source)
        try:
            class Memref3(ctypes.Structure):
                _fields_ = [
                    ("allocated", ctypes.POINTER(ctypes.c_float)),
                    ("aligned", ctypes.POINTER(ctypes.c_float)),
                    ("offset", ctypes.c_int64),
                    ("sizes", ctypes.c_int64 * 3),
                    ("strides", ctypes.c_int64 * 3),
                ]

            data = (ctypes.c_float * 6)(0.0, 0.18, 1.0, 8.0, 1e20, 3.4028234663852886e38)
            output = (ctypes.c_float * 6)()
            sizes = (ctypes.c_int64 * 3)(1, 2, 3)
            strides = (ctypes.c_int64 * 3)(6, 3, 1)
            src = Memref3(data, data, 0, sizes, strides)
            dst = Memref3(output, output, 0, sizes, strides)
            kernel = ctypes.CDLL(library)._mlir_ciface_tone_map_aces_3d
            kernel.argtypes = [ctypes.POINTER(Memref3), ctypes.POINTER(Memref3)]
            kernel.restype = None
            kernel(ctypes.byref(src), ctypes.byref(dst))
            self.assertEqual(output[0], 0.0)
            self.assertGreater(output[1], 0.20)
            self.assertLess(output[1], 0.35)
            self.assertEqual(list(output)[3:], [1.0, 1.0, 1.0])
        finally:
            os.remove(library)

if __name__ == "__main__":
    unittest.main()
